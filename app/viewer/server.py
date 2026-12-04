"""Loopback-only static console and bounded read-only JSON queries."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlsplit

from web_agent.app.launcher.state import StateStore
from web_agent.app.paths import DEFAULT_PATHS
from web_agent.observability.view import RunView, integer
from web_agent.storage.active_run import read_active


STATIC = Path(__file__).parent / "static"
ASSETS = {"/": "index.html", "/index.html": "index.html", "/app.css": "app.css", "/app.js": "app.js",
          "/model.js": "model.js", "/demo.js": "demo.js"}


class ConsoleApp:
    def __init__(self, *, view=None, state_directory=None, liveness=None, demo=False, port=8787):
        self.view = view
        self.state_directory = state_directory
        self.liveness = liveness
        self.demo, self.port = demo, port

    def services(self, state=None):
        if self.demo or self.state_directory is None:
            return {}
        from web_agent.app.launcher.config import ProcessIdentity
        state = state if state is not None else StateStore(self.state_directory).load()
        result = {}
        for name, record in state["services"].items():
            alive = None
            if self.liveness:
                try:
                    alive = self.liveness(ProcessIdentity(**record["identity"]))
                except OSError:
                    pass
            result[name] = {"pid": record["identity"]["pid"], "alive": alive, "adopted": record.get("adopted", False)}
        return result

    def info(self):
        state = None
        if not self.demo and self.state_directory is not None:
            state = StateStore(self.state_directory).load()
        services = self.services(state)
        active = None
        record = state["services"].get("agent") if state else None
        if (record and services.get("agent", {}).get("alive") is True
                and record.get("session_id") and self.view is not None):
            marker = read_active(self.view.events.database_path.parent)
            if (marker and marker["status"] == "running"
                    and marker["session_id"] == record["session_id"]
                    and marker["pid"] == record["identity"]["pid"]):
                active = {key: marker[key] for key in ("thread_id", "run_id", "pid")}
        return {"version": "6B", "demo": self.demo, "read_only": True,
                "services": services, "active_task": active}

    def json_route(self, route, args):
        def value(name, default=None):
            values = args.get(name, [default])
            if len(values) != 1 or values[0] is None or len(str(values[0])) > 2048:
                raise ValueError("invalid query parameter")
            return values[0]
        if route == "/api/info":
            return self.info()
        if self.demo or self.view is None:
            raise LookupError("demo data is provided by the static client")
        if route == "/api/tasks":
            return self.view.tasks(value("offset", "0"))
        thread = value("thread_id")
        if "live_run_id" in args:
            current = self.info()["active_task"]
            if (current is None or current["thread_id"] != thread
                    or current["run_id"] != value("live_run_id")):
                raise LookupError("running task changed or ended")
        if route == "/api/task":
            return self.view.task(thread)
        if route == "/api/timeline":
            return self.view.timeline(thread, value("cursor", "") or None, integer(value("limit", "100"), 200))
        if route == "/api/calls":
            return self.view.calls(thread, value("after", "0"))
        if route == "/api/call":
            return self.view.call(thread, value("call_id"), value("offset", "0"))
        if route == "/api/part":
            return self.view.call_part(thread, value("call_id"), value("part"), value("index", "0"), value("offset", "0"))
        if route == "/api/event":
            return self.view.event(thread, value("event_id"), value("offset", "0"))
        raise LookupError("unknown route")

    def request(self, method, target, headers):
        allowed = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        response_headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"}
        def result(status, payload, kind="application/json; charset=utf-8"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            return status, {**response_headers, "Content-Type": kind}, body
        if headers.get("Host") not in allowed or headers.get("Sec-Fetch-Site") == "cross-site":
            return result(403, {"error": "local_origin_required"})
        if headers.get("Origin") and headers["Origin"] not in {"http://" + host for host in allowed}:
            return result(403, {"error": "local_origin_required"})
        if method != "GET":
            return result(405, {"error": "read_only"})
        parsed = urlsplit(target)
        try:
            if parsed.path in ASSETS:
                path = STATIC / ASSETS[parsed.path]
                return result(200, path.read_bytes(), (mimetypes.guess_type(path.name)[0] or "application/octet-stream") + "; charset=utf-8")
            args = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=12)
            return result(200, self.json_route(parsed.path, args))
        except LookupError:
            return result(404, {"error": "record_unavailable"})
        except (ValueError, TypeError):
            return result(400, {"error": "invalid_query_or_record"})
        except (OSError, sqlite3.Error):
            return result(503, {"error": "record_temporarily_unavailable"})


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, headers, body = app.request("GET", self.path, self.headers)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            status, headers, body = app.request("POST", self.path, self.headers)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m web_agent.console", description=__doc__)
    parser.add_argument("--demo", action="store_true", help="show synthetic demo without opening task storage")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--runtime-directory", type=Path, default=DEFAULT_PATHS.runtime_directory)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_PATHS.deployment_directory / ".services")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    liveness = None
    if not args.demo:
        from web_agent.app.launcher.windows import NativeWindows
        try:
            liveness = NativeWindows().alive
        except OSError:
            pass
    app = ConsoleApp(view=None if args.demo else RunView(args.runtime_directory / "events.sqlite3"),
                     state_directory=args.state_dir, liveness=liveness, demo=args.demo, port=args.port)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app)) as server:
            print(f"Web Agent 6B · http://127.0.0.1:{args.port}/{'?demo=1' if args.demo else ''} · read-only", flush=True)
            server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print(f"Console startup failed: {type(exc).__name__}", flush=True)
        return 1
    return 0
