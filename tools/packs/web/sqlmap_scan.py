"""SQLMap wrapper with bounded findings and failure diagnostics."""

import re
import subprocess
import sys
from typing import Annotated, Optional

from langchain.tools import tool

from web_agent.shared.json_bounds import bounded_rows, clip_text
from web_agent.domain.tool_results import tool_result

_TOOL = "sqlmap_scan"
_PARAMETER = re.compile(r"^\s*Parameter:\s*(.*?)\s*\(([^)]+)\)", re.I | re.M)


def _parse_sqlmap(output: str) -> dict:
    points = []
    seen = set()
    matches = list(_PARAMETER.finditer(output))
    truncated = False
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(output)
        block = output[match.end():stop]
        types = re.findall(r"^\s*Type:\s*([^\r\n]+)", block, flags=re.I | re.M)
        for technique in types or [""]:
            key = (match[1], match[2], technique)
            if key in seen:
                continue
            seen.add(key)
            row = {"param": clip_text(key[0], 240), "location": clip_text(key[1], 160)}
            if technique:
                row["type"] = clip_text(technique, 240)
            truncated |= (row["param"], row["location"], row.get("type", "")) != key
            points.append(row)
    result = {"vulnerable": bool(points)}
    if points:
        result["injectable_points"] = bounded_rows(points, 5400)
        result["points_found"] = len(points)
        omitted = len(points) - len(result["injectable_points"])
        if omitted:
            result["omitted"] = omitted
            truncated = True
    else:
        lower = output.lower()
        result["not_injectable"] = "not injectable" in lower or "all tested parameters" in lower
    if match := re.search(r"back-end DBMS:\s*([^\r\n]+)", output, re.I):
        result["dbms"] = clip_text(match[1].strip(), 220)
        truncated |= result["dbms"] != match[1].strip()
    if truncated:
        result["truncated"] = True
    return result


def _diagnostics(output: str) -> list[str]:
    relevant = (line.strip() for line in output.splitlines()
                if re.search(r"error|critical|failed|not injectable|timeout|no module", line, re.I))
    return [clip_text(line, 300) for line in list(dict.fromkeys(relevant))[-3:]]


@tool
def sqlmap_scan(
    url: Annotated[str, "授权目标 URL"],
    data: Annotated[Optional[str], "POST 表单字符串"] = None,
    param: Annotated[Optional[str], "指定测试参数"] = None,
    level: Annotated[int, "扫描等级 1–5，默认 1"] = 1,
    timeout: Annotated[int, "扫描时限秒数，默认 90"] = 90,
) -> dict:
    """返回 SQLMap 判定、参数、类型及必要的失败诊断。"""
    if not 1 <= level <= 5 or timeout < 1:
        return tool_result(_TOOL, {}, kind="invalid_argument", error="扫描等级或时限无效")
    cmd = [sys.executable, "-m", "sqlmap.sqlmap", "-u", url, "--batch", "--disable-coloring",
           "--level", str(level), "--risk", "1", "-v", "0"]
    if data:
        cmd += ["--data", data]
    if param:
        cmd += ["-p", param]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        captured = [(part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part or "")
                    for part in (exc.stdout, exc.stderr)]
        partial = _parse_sqlmap("\n".join(captured))
        partial["partial"] = True
        return tool_result(_TOOL, partial, kind="timeout", error=f"扫描超过 {timeout} 秒")
    except OSError as exc:
        return tool_result(_TOOL, {}, kind="scanner_unavailable", error=str(exc))

    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = _parse_sqlmap(output)
    if proc.returncode:
        parsed["exit_code"] = proc.returncode
        diagnostics = _diagnostics(output)
        if diagnostics:
            parsed["diagnostics"] = diagnostics
        kind = "scanner_unavailable" if "No module named" in output else "scan_failed"
        return tool_result(_TOOL, parsed, kind=kind, error=f"sqlmap 退出码 {proc.returncode}")
    return tool_result(_TOOL, parsed)
