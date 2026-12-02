import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from subprocess import CompletedProcess, TimeoutExpired
from threading import Thread
from types import SimpleNamespace

import docker
import pytest
import requests
from urllib3.exceptions import ReadTimeoutError

from web_agent.tools.packs.code import tools as code_exec
from web_agent.tools.packs.web import dirsearch_scan
from web_agent.tools.packs.web import http_request
from web_agent.tools.packs.web import port_scan
from web_agent.tools.packs.web import raw_http_request
from web_agent.tools.packs.web import source_reader
from web_agent.tools.packs.web import sqlmap_scan
from web_agent.domain.tool_results import RESULT_LIMIT


def check(result, *, ok=True, kind=None):
    assert result["ok"] is ok, result
    assert result.get("error_kind") == kind
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= RESULT_LIMIT
    return result["data"]


@pytest.mark.parametrize("module, name", [
    (http_request, "http_request"), (raw_http_request, "raw_http_request"),
])
def test_http_selects_and_bounds_fields_before_return(monkeypatch, module, name):
    tool = getattr(module, name)
    calls = []
    body = ("<html><body>正文" + "中\n" * 15000 + "flag{end_fixture}"
            + "<!--repeat-->" * 100 + "<script>repeat_script</script></body></html>")
    headers = {"Content-Type": "text/html", "Location": "/next", "Server": "fixture",
               "Set-Cookie": "test=1", "Date": "noise"}
    headers.update({f"X-Trace-{i}": "中" * 1000 for i in range(30)})

    def send(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text=body, url="http://fixture/next", status_code=302, headers=headers)

    monkeypatch.setattr(module.requests, "request", send)
    args = {"url": "http://fixture", "method": "POST"}
    if name == "raw_http_request":
        args["body"] = "raw%2B+text"
    result = check(tool.invoke(args))
    assert result["status"] == 302 and result["url"].endswith("/next")
    assert result["headers"]["location"] == "/next"
    assert result["headers"]["set-cookie"] == "test=1" and "date" not in result["headers"]
    assert result["zones"]["comments"] == ["repeat"] and "repeat_script" not in result["text"]
    assert result["truncated"] and result["flag_found"] == "flag{end_fixture}"
    if name == "raw_http_request":
        assert calls[0]["data"] == args["body"]

    def fail(**kwargs):
        raise requests.exceptions.Timeout("中" * 12000)

    monkeypatch.setattr(module.requests, "request", fail)
    check(tool.invoke({**args, "url": "http://fixture/" + "中" * 4000}), ok=False, kind="timeout")


def test_source_pages_preserve_long_lines_and_reject_changed_versions(monkeypatch):
    original = "  start\r\n" + "字\t" * 8000 + "\r\nflag{source_fixture}\n"
    response = SimpleNamespace(url="http://fixture/source", status_code=200, text=original)
    monkeypatch.setattr(source_reader.requests, "get", lambda *a, **kw: response)
    args = {"url": response.url}
    parts = []
    cursor_inside_line = False
    while True:
        page = check(source_reader.source_reader.invoke(args))
        parts.append(page["lines"])
        if not page["has_more"]:
            break
        cursor_inside_line |= page["next_start_offset"] > 0
        args.update(start_line=page["next_start_line"], start_offset=page["next_start_offset"],
                    source_version=page["source_version"])
    assert "".join(parts) == original and cursor_inside_line
    assert page["flag_found"] == "flag{source_fixture}"
    response.text = "changed"
    check(source_reader.source_reader.invoke(args), ok=False, kind="source_changed")
    check(source_reader.source_reader.invoke({"url": response.url, "base64_decode": True, "start_line": 0}),
          ok=False, kind="invalid_argument")
    response.text = "%%%INVALID%%%"
    check(source_reader.source_reader.invoke({"url": response.url, "base64_decode": True}),
          ok=False, kind="decode_failed")


def test_dirsearch_distinguishes_partial_coverage_no_hits_and_failure(monkeypatch):
    mode = "partial"

    class Fuzzer:
        def __init__(self, **kwargs):
            self.callbacks = kwargs

        def run(self):
            if mode == "failure":
                self.callbacks["on_error"](requests.exceptions.ConnectTimeout("offline"))
            elif mode == "empty":
                self.callbacks["on_not_found"](SimpleNamespace(body=b"missing"))
            else:
                self.callbacks["on_error"](requests.exceptions.ConnectTimeout("offline"))
                for i in range(40):
                    path = f"/p{i:02}-" + "中" * 600
                    self.callbacks["on_result"](SimpleNamespace(
                        path=path, status=200, length=1024, content_type="text/html", redirect="",
                        body=b"flag{scan_fixture}" if i == 39 else b"ok",
                    ))
                self.callbacks["on_result"](SimpleNamespace(
                    path=path, status=200, length=1024, content_type="text/html", redirect="", body=b"ok",
                ))

    monkeypatch.setattr(dirsearch_scan.dirsearch, "DirsearchFuzzer", Fuzzer)
    tool = dirsearch_scan.dirsearch_scan
    args = {"url": "http://fixture"}
    data = check(tool.invoke(args))
    assert data["paths_found"] == 40 and data["partial"] and data["omitted"]
    assert data["flag_found"] == "flag{scan_fixture}" and data["truncated"]
    mode = "empty"
    assert check(tool.invoke(args))["paths_found"] == 0
    mode = "failure"
    check(tool.invoke(args), ok=False, kind="timeout")


def test_port_scan_bounds_banners_and_reports_failed_probes(monkeypatch):
    monkeypatch.setattr(port_scan.socket, "getaddrinfo", lambda *a, **kw: [])
    monkeypatch.setattr(port_scan, "_probe", lambda _, port, __: (
        "timeout", "",
    ) if port == 41 else ("open", ("中" * 2000 + ("\nflag{port_fixture}" if port == 40 else ""))))
    args = {"target": "fixture", "ports": "1-41"}
    data = check(port_scan.port_scan.invoke(args))
    assert data["open_count"] == 40 and data["omitted"] == 20
    assert data["flag_found"] == "flag{port_fixture}" and data["partial"]
    assert data["probe_errors"] == {"timeout": 1}
    check(port_scan.port_scan.invoke({**args, "ports": "70000-90000"}), ok=False, kind="invalid_argument")
    check(port_scan.port_scan.invoke({**args, "ports": "41"}), ok=False, kind="probe_failed")
    monkeypatch.setattr(port_scan, "_probe", lambda *a: ("closed", ""))
    assert check(port_scan.port_scan.invoke({**args, "ports": "41"}))["open_ports"] == []


def test_sqlmap_projects_findings_and_keeps_partial_results(monkeypatch):
    lines = ["back-end DBMS: fixture DBMS"]
    for i in range(60):
        lines += [f"Parameter: p{i}-" + "中" * 300 + " (GET)", "    Type: demo"]
    output = "\n".join(lines)
    tool = sqlmap_scan.sqlmap_scan
    monkeypatch.setattr(sqlmap_scan.subprocess, "run", lambda *a, **kw: CompletedProcess([], 0, output, ""))
    data = check(tool.invoke({"url": "http://fixture"}))
    assert data["points_found"] == 60 and data["truncated"] and data["omitted"]
    assert data["dbms"] == "fixture DBMS" and data["injectable_points"][0]["type"] == "demo"
    assert "raw_tail" not in data

    def timeout(*args, **kwargs):
        raise TimeoutExpired("fixture", 1, output=output.encode("utf-8"))

    monkeypatch.setattr(sqlmap_scan.subprocess, "run", timeout)
    data = check(tool.invoke({"url": "http://fixture"}), ok=False, kind="timeout")
    assert data["partial"] and data["vulnerable"]
    monkeypatch.setattr(sqlmap_scan.subprocess, "run",
                        lambda *a, **kw: CompletedProcess([], 0, "all tested parameters", ""))
    assert check(tool.invoke({"url": "http://fixture"}))["not_injectable"]


@pytest.mark.parametrize("mode, kind", [
    ("ok", None), ("timeout", "timeout"), ("wrapped_timeout", "timeout"), ("exit", "execution_failed"),
    ("cleanup", "cleanup_failed"), ("missing", "image_missing"),
    ("engine", "docker_unavailable"),
])
def test_docker_keeps_bounded_evidence_and_cleans_container(monkeypatch, mode, kind):
    calls = []

    def create(**kwargs):
        if mode == "missing":
            raise docker.errors.ImageNotFound("fixture")
        assert kwargs["network_mode"] == "none"
        return SimpleNamespace(start=lambda: calls.append("start"), wait=wait, logs=logs, remove=remove)

    def connect(**kwargs):
        if mode == "engine":
            raise docker.errors.DockerException("unavailable")
        return SimpleNamespace(containers=SimpleNamespace(create=create), close=lambda: calls.append("close"))

    def wait(**kwargs):
        if mode == "timeout":
            raise requests.exceptions.ReadTimeout("fixture")
        if mode == "wrapped_timeout":
            raise requests.exceptions.ConnectionError(ReadTimeoutError(None, None, "fixture"))
        return {"StatusCode": 1 if mode == "exit" else 0}

    def logs(*, stdout, stderr):
        return ("起" * 9000 + "\nflag{docker_fixture}\n" + "终" * 9000).encode("utf-8") if stdout else b"note"

    def remove(*, force):
        assert force
        calls.append("remove")
        if mode == "cleanup":
            raise docker.errors.DockerException("cleanup failed")

    monkeypatch.setattr(code_exec.docker, "from_env", connect)
    data = check(code_exec.run_python_in_docker.invoke({"code": "print('fixture')"}),
                 ok=kind is None, kind=kind)
    if mode not in {"missing", "engine"}:
        assert calls == ["start", "remove", "close"]
        assert data["flag_found"] == "flag{docker_fixture}" and data["truncated"]
        assert data["stdout"].startswith("起") and data["stdout"].endswith("终")
    elif mode == "missing":
        assert calls == ["close"]


@pytest.mark.skipif(os.getenv("WEB_AGENT_LOCAL_TOOLS_SMOKE") != "1", reason="requires loopback sockets")
def test_local_http_source_dirsearch_and_tcp(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/source")
                self.end_headers()
                return
            body = b"local fixture\n" if self.path == "/source" else b"missing"
            self.send_response(200 if self.path == "/source" else 404)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    port = server.server_address[1]
    origin = f"http://127.0.0.1:{port}"
    try:
        assert check(http_request.http_request.invoke({"url": origin + "/source", "method": "GET"}))["status"] == 200
        redirected = check(http_request.http_request.invoke({"url": origin + "/redirect", "method": "GET"}))
        assert redirected["status"] == 200 and redirected["url"] == origin + "/source"
        raw = "a=%2B+value"
        echoed = check(raw_http_request.raw_http_request.invoke({
            "url": origin + "/echo", "method": "POST", "body": raw,
        }))
        assert echoed["text"] == raw
        assert check(source_reader.source_reader.invoke({"url": origin + "/source"}))["lines"] == "local fixture\n"
        monkeypatch.setattr(dirsearch_scan, "CTF_WORDLIST", ["source", "missing"])
        assert check(dirsearch_scan.dirsearch_scan.invoke({"url": origin, "delay": 0}))["paths_found"] == 1
        assert check(port_scan.port_scan.invoke({
            "target": origin, "ports": str(port), "timeout": 0.2,
        }))["open_ports"][0]["port"] == port
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


@pytest.mark.skipif(os.getenv("WEB_AGENT_DOCKER_SMOKE") != "1", reason="requires local Docker image")
def test_real_docker_output_exit_and_cleanup():
    client = docker.from_env(timeout=5)
    try:
        client.images.get("python:3.10-slim")
        before = {item.id for item in client.containers.list(all=True)}
        output = check(code_exec.run_python_in_docker.invoke({"code": "print('local fixture')"}))
        assert output["stdout"] == "local fixture"
        result = check(code_exec.run_python_in_docker.invoke({"code": "raise SystemExit(3)"}),
                       ok=False, kind="execution_failed")
        assert result["exit_code"] == 3
        check(code_exec.run_python_in_docker.invoke({"code": "import time; time.sleep(3)", "timeout": 1}),
              ok=False, kind="timeout")
        assert {item.id for item in client.containers.list(all=True)} == before
    finally:
        client.close()
