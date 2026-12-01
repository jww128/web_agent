"""Directory scan with a bounded result and explicit partial coverage."""

import math
import time
from typing import Annotated
from urllib.parse import urlsplit

import dirsearch
import requests
from langchain.tools import tool

from web_agent.tools.packs.web.response_projection import flag_in
from web_agent.shared.json_bounds import bounded_rows, clip_text
from web_agent.domain.tool_results import tool_result
CTF_WORDLIST = [
    # 信息泄露类
    "robots.txt", "sitemap.xml", ".env", ".git/", ".svn/", ".htaccess",
    ".DS_Store", ".gitignore", "www.zip", "web.zip", "backup.zip",
    "source.zip", "site.zip", "index.php.bak", "index.php~",
    "index.php.swp", "index.php.old", "config.php.bak", "db.sql",
    "database.sql", "dump.sql", "data.sql", "flag.php", "flag.txt",
    "flag", "flag1.php", "flag2.php", "h1dd3n.txt", "secret",
    "secret.txt", "hidden",
    # 常见入口类
    "admin", "admin/", "admin.php", "admin.html", "login", "login.php",
    "login.html", "register.php", "api", "api.php", "api/", "upload",
    "upload.php", "uploads/", "file.php", "read.php", "view.php",
    "download.php", "include.php", "test.php", "info.php", "phpinfo.php",
    "console", "debug", "editor", "swagger", "graphql", "backup",
    "backups", "source", "src", "config.php", "config", "shell.php",
    "cmd.php", "eval.php", "webshell.php",
]

_TOOL = "dirsearch_scan"


class _SlowSession(requests.Session):
    def __init__(self, delay: float, deadline: float):
        super().__init__()
        self.delay = delay
        self.deadline = deadline

    def request(self, *args, **kwargs):
        remaining = self.deadline - time.monotonic()
        if remaining <= self.delay:
            raise TimeoutError("目录扫描达到总时限")
        time.sleep(self.delay)
        kwargs["timeout"] = min(kwargs["timeout"], remaining - self.delay)
        return super().request(*args, **kwargs)


@tool
def dirsearch_scan(
    url: Annotated[str, "授权 Web 目标根 URL"],
    delay: Annotated[float, "每个请求的限速间隔秒数，默认 0.05"] = 0.05,
    timeout: Annotated[float, "整次扫描总时限秒数，默认 60"] = 60,
) -> dict:
    """扫描目录和文件，返回有界的路径、状态码和响应特征。"""
    try:
        target = urlsplit(url)
        if target.scheme not in {"http", "https"} or not target.hostname:
            raise ValueError("URL 需要 HTTP 或 HTTPS 主机")
        if not math.isfinite(delay) or not math.isfinite(timeout) or delay < 0 or timeout <= 0:
            raise ValueError("扫描时限或间隔无效")
    except ValueError as exc:
        return tool_result(_TOOL, {}, kind="invalid_argument", error=str(exc))

    paths = {}
    errors = {}
    responses = failed = 0
    candidate = None
    truncated = False

    def on_response(response):
        nonlocal responses, candidate
        responses += 1
        if candidate is None:
            candidate = flag_in(response.body.decode("utf-8", errors="replace"))

    def on_result(response):
        nonlocal truncated
        on_response(response)
        row = {"status": response.status, "length": response.length}
        for key, limit in (("path", 360), ("content_type", 160), ("redirect", 360)):
            original = getattr(response, key)
            if original:
                shown = clip_text(original, limit)
                row[key] = shown
                truncated |= shown != original
        paths[(response.path, response.status)] = row

    def on_error(exc):
        nonlocal failed
        failed += 1
        label = "timeout" if isinstance(exc, requests.exceptions.Timeout) else clip_text(type(exc).__name__, 96)
        errors[label] = errors.get(label, 0) + 1

    deadline = time.monotonic() + timeout
    config = dirsearch.FuzzerConfig(
        url=url, wordlist=CTF_WORDLIST, extensions=(), timeout=10.0,
        exclude_status_codes=frozenset({404}), session_factory=lambda: _SlowSession(delay, deadline),
    )
    kind, error = None, ""
    try:
        dirsearch.DirsearchFuzzer(
            config=config, on_result=on_result, on_not_found=on_response, on_error=on_error,
        ).run()
    except TimeoutError as exc:
        kind, error = "timeout", str(exc)
    except Exception as exc:
        kind, error = "scan_failed", str(exc)

    data = {"responses": responses, "paths_found": len(paths)}
    if paths:
        ranked = sorted(paths.values(), key=lambda row: (row["status"] // 100, row.get("path", "")))
        data["paths"] = bounded_rows(ranked, 5800)
        omitted = len(paths) - len(data["paths"])
        if omitted:
            data["omitted"] = omitted
            truncated = True
    if candidate:
        data["flag_found"] = candidate
    if failed:
        data["failed_requests"] = failed
        data["error_counts"] = dict(sorted(errors.items())[:6])
        if responses == 0 and kind is None:
            kind = "timeout" if errors.get("timeout") == failed else "scan_failed"
            error = "扫描未收到任何响应"
    if (failed or kind) and responses:
        data["partial"] = True
    if truncated:
        data["truncated"] = True
    return tool_result(_TOOL, data, kind=kind, error=error)
