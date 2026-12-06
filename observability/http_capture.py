"""Best-effort JSON snapshots from existing HTTP clients; never reads a stream.

Headers, URLs, credentials and unfiltered bytes are never persisted. Client
settings and model results are untouched. A prepared request is not delivery proof.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging

import httpx

from web_agent.shared.message_privacy import without_history_reasoning
from web_agent.storage.trace import TraceStore


_active = ContextVar("web_agent_http_capture", default=None)
_MARKER = "_web_agent_json_capture"
LIMIT = 32 * 1024 * 1024
log = logging.getLogger(__name__)


def filtered(value):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"reasoning_content", "invalid_tool_calls"}:
                continue
            if key == "tool_calls" and isinstance(item, list):
                valid = []
                for call in item:
                    try:
                        function = call["function"]
                        if (call.get("type") != "function" or not call.get("id")
                                or not function.get("name") or not isinstance(json.loads(function["arguments"]), dict)):
                            continue
                        valid.append(filtered(call))
                    except (KeyError, ValueError, TypeError):
                        continue
                result[key] = valid
            elif key == "content" and value.get("role") == "tool" and value.get("name") == "read_history" and isinstance(item, str):
                result[key] = filtered(without_history_reasoning(item))
            else:
                result[key] = filtered(item)
        return result
    if isinstance(value, list):
        return [filtered(item) for item in value]
    if isinstance(value, str) and '"reasoning_content"' in value:
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                return json.dumps(filtered(parsed), ensure_ascii=False)
        except (ValueError, RecursionError):
            pass
    return value


class Capture:
    def __init__(self, events, thread_id, call_id):
        self.events, self.thread_id, self.call_id = events, thread_id, call_id
        self.store = TraceStore(events.database_path.parent / "trace.sqlite3")
        self.requests, self.responses = [], {}

    def emit(self, kind, data):
        self.store.append(thread_id=self.thread_id, run_id="http:" + self.call_id,
                          node_execution_id="http:" + self.call_id, call_id=self.call_id, kind=kind, data=data)

    def snapshot(self, kind, attempt, raw, **metadata):
        data = {"attempt": attempt, **metadata}
        if len(raw) > LIMIT:
            self.emit(kind, {**data, "state": "too_large"})
            return
        try:
            payload = json.loads(raw)
            if not isinstance(payload, (dict, list)):
                raise ValueError("not a JSON object")
        except (ValueError, UnicodeError, RecursionError):
            self.emit(kind, {**data, "state": "not_json"})
            return
        public = filtered(payload)
        redacted = public != payload
        text = json.dumps(public, ensure_ascii=False, separators=(",", ":")) if redacted else raw.decode("utf-8")
        if len(text.encode("utf-8")) > LIMIT:
            self.emit(kind, {**data, "state": "too_large"})
            return
        reference, _ = self.events.blob_store.put_text(text)
        self.emit(kind, {**data, "state": "captured", "body_ref": reference, "redacted": redacted})

    def request(self, request):
        attempt = len(self.requests) + 1
        self.requests.append(request)
        try:
            self.snapshot("http_request", attempt, request.content)
        except httpx.RequestNotRead:
            self.emit("http_request", {"attempt": attempt, "state": "not_buffered"})

    def response(self, response):
        for index, request in enumerate(self.requests, 1):
            if response.request is request and index not in self.responses:
                self.responses[index] = response
                break

    def finish(self):
        for index in range(1, len(self.requests) + 1):
            response = self.responses.get(index)
            try:
                if response is None:
                    self.emit("http_response", {"attempt": index, "state": "not_observed"})
                elif not 200 <= response.status_code < 300:
                    # Existing failed-call records retain categories, not error
                    # bodies which can echo credentials or request contents.
                    self.emit("http_response", {"attempt": index, "state": "http_error", "status_code": response.status_code})
                else:
                    try:
                        raw = response.content  # Cached only. Never read()/aread().
                    except httpx.ResponseNotRead:
                        self.emit("http_response", {"attempt": index, "state": "not_buffered", "status_code": response.status_code})
                        continue
                    self.snapshot("http_response", index, raw, status_code=response.status_code)
            except Exception as exc:
                failure(exc)
        self.requests.clear()
        self.responses.clear()


def failure(exc):
    log.warning("HTTP observation unavailable: error_type=%s", type(exc).__name__)


def on_request(request):
    capture = _active.get()
    if capture is not None:
        try:
            capture.request(request)
        except Exception as exc:
            failure(exc)


def on_response(response):
    capture = _active.get()
    if capture is not None:
        try:
            capture.response(response)
        except Exception as exc:
            failure(exc)


async def on_async_request(request):
    on_request(request)


async def on_async_response(response):
    on_response(response)


def install_http_observer(model):
    """Append hooks to recognised existing clients; return the same model."""
    for root_name, resource_name, asynchronous in (("root_client", "client", False), ("root_async_client", "async_client", True)):
        try:
            root = getattr(model, root_name, None)
            if root is None:
                root = getattr(getattr(model, resource_name, None), "_client", None)
            client = getattr(root, "_client", None)
            expected = httpx.AsyncClient if asynchronous else httpx.Client
            if not isinstance(client, expected) or getattr(client, _MARKER, False):
                continue
            client.event_hooks["request"].append(on_async_request if asynchronous else on_request)
            client.event_hooks["response"].append(on_async_response if asynchronous else on_response)
            setattr(client, _MARKER, True)
        except Exception as exc:
            failure(exc)
    return model


@contextmanager
def capture_scope(events, thread_id, call_id):
    capture = None
    if events is not None and isinstance(call_id, str) and call_id:
        try:
            capture = Capture(events, thread_id, call_id)
        except Exception as exc:
            failure(exc)
    token = _active.set(capture)
    try:
        yield
    finally:
        try:
            if capture is not None:
                try:
                    capture.finish()
                except Exception as exc:
                    failure(exc)
        finally:
            _active.reset(token)
