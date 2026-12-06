"""Actual SDK serialization with mocked HTTP only; fresh synthetic stores."""
from contextvars import copy_context
import json
from types import SimpleNamespace

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from openai import OpenAI
import pytest

from web_agent.models.gateway import ModelGateway
from web_agent.observability.http_capture import capture_scope, install_http_observer
from web_agent.observability.view import RunView
from web_agent.storage.events import BlobStore, EventStore, EventType


def store(tmp_path):
    return EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))


def response():
    return {"id": "fixture-response", "object": "chat.completion", "created": 0, "model": "fixture-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"fixture":true}',
               "reasoning_content": "SYNTHETIC_PRIVATE_MARKER"}, "finish_reason": "stop"}]}


def test_sdk_wire_snapshot_includes_final_extra_body_and_preserves_client(tmp_path):
    events = store(tmp_path)
    observed = []
    def dispatch(request):
        observed.append(json.loads(request.content))
        return httpx.Response(200, json=response())
    prior = []
    with httpx.Client(transport=httpx.MockTransport(dispatch), timeout=17,
                      event_hooks={"request": [lambda request: prior.append("request")]}) as client:
        sdk = OpenAI(api_key="synthetic-placeholder", base_url="https://fixture.invalid/v1", http_client=client, max_retries=0)
        model = SimpleNamespace(root_client=sdk, root_async_client=None)
        install_http_observer(model); install_http_observer(model)
        assert sdk._client is client and client.timeout.read == 17
        assert len(client.event_hooks["request"]) == 2
        with capture_scope(events, "fixture", "call-1"):
            sdk.chat.completions.create(model="fixture-model", messages=[{"role": "user", "content": "Synthetic input"}],
                max_tokens=8, extra_body={"max_tokens": 12, "fixture_option": True})
        assert observed[0]["max_tokens"] == 12 and "extra_body" not in observed[0]
        assert prior == ["request"]
    rows = RunView(events.database_path).traces.rows("SELECT kind,data_json FROM observations ORDER BY sequence")
    request = json.loads(rows[0]["data_json"])
    assert json.loads(events.blob_store.get_text(request["body_ref"])) == observed[0]
    reply = json.loads(rows[1]["data_json"])
    assert "SYNTHETIC_PRIVATE_MARKER" not in events.blob_store.get_text(reply["body_ref"])
    assert "synthetic-placeholder" not in json.dumps(rows)


def test_response_hook_never_reads_unconsumed_stream_and_no_scope_is_noop(tmp_path):
    events = store(tmp_path)
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            raise AssertionError("observer consumed stream")
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Stream()))) as client:
        install_http_observer(SimpleNamespace(root_client=SimpleNamespace(_client=client), root_async_client=None))
        with capture_scope(events, "fixture", "call-stream"):
            reply = client.send(client.build_request("POST", "https://fixture.invalid", json={"messages": []}), stream=True)
        reply.close()
    rows = RunView(events.database_path).traces.rows("SELECT data_json FROM observations WHERE kind='http_response'")
    assert json.loads(rows[0]["data_json"])["state"] == "not_buffered"


def test_async_hooks_keep_concurrent_call_identity(tmp_path):
    events = store(tmp_path)
    # Windows asyncio creates a socketpair even for mocked I/O. Drive these
    # non-suspending hooks directly instead of weakening the offline guard.
    def drive(coroutine):
        try:
            with pytest.raises(StopIteration):
                coroutine.send(None)
        finally:
            coroutine.close()
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})))
    install_http_observer(SimpleNamespace(root_client=None, root_async_client=SimpleNamespace(_client=client)))
    pairs = []
    for identity in ("call-a", "call-b"):
        context = copy_context()
        scope = capture_scope(events, "fixture", identity)
        context.run(scope.__enter__)
        request = httpx.Request("POST", "https://fixture.invalid", json={"identity": identity})
        pairs.append((context, scope, request))
    for context, scope, request in pairs:
        context.run(drive, client.event_hooks["request"][0](request))
    for context, scope, request in reversed(pairs):
        reply = httpx.Response(200, json={"value": "fixture"}, request=request)
        context.run(drive, client.event_hooks["response"][0](reply))
        context.run(scope.__exit__, None, None, None)
    drive(client.aclose())
    rows = RunView(events.database_path).traces.rows("SELECT call_id,kind,data_json FROM observations")
    for row in rows:
        if row["kind"] == "http_request":
            payload = json.loads(events.blob_store.get_text(json.loads(row["data_json"])["body_ref"]))
            assert payload["identity"] == row["call_id"]


def test_multiple_attempts_are_preserved_and_observation_failure_does_not_change_result(tmp_path, monkeypatch):
    events = store(tmp_path)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"fixture": True}))) as client:
        install_http_observer(SimpleNamespace(root_client=SimpleNamespace(_client=client), root_async_client=None))
        with capture_scope(events, "fixture", "multiple"):
            request = client.build_request("POST", "https://fixture.invalid", json={"attempt": "fixture"})
            client.send(request)
            client.send(request)
        rows = RunView(events.database_path).traces.rows("SELECT data_json FROM observations WHERE kind='http_request'")
        assert [json.loads(row["data_json"])["attempt"] for row in rows] == [1, 2]
        replies = RunView(events.database_path).traces.rows("SELECT data_json FROM observations WHERE kind='http_response'")
        assert [json.loads(row["data_json"])["state"] for row in replies] == ["captured", "captured"]
        monkeypatch.setattr("web_agent.observability.http_capture.TraceStore.append", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("fixture failure")))
        with capture_scope(events, "fixture", "failed-observation"):
            assert client.post("https://fixture.invalid", json={"fixture": True}).json() == {"fixture": True}


@pytest.mark.parametrize("exception", [RuntimeError, KeyboardInterrupt])
def test_gateway_preserves_original_exception_and_does_not_invent_http(tmp_path, exception):
    events = store(tmp_path)
    def failed():
        raise exception("synthetic failure")
    with pytest.raises(exception):
        ModelGateway(events).invoke(call=failed, messages=[HumanMessage(content="Synthetic input")],
            thread_id="fixture", role="primary", stage="fixture", epoch=0)
    assert not (tmp_path / "trace.sqlite3").exists()


def test_raw_query_prefers_captured_json_and_legacy_is_explicit(tmp_path):
    events = store(tmp_path)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic body"}}]}))) as client:
        install_http_observer(SimpleNamespace(root_client=SimpleNamespace(_client=client), root_async_client=None))
        def call():
            client.post("https://fixture.invalid", json={"messages": [{"role": "user", "content": "SYNTHETIC_BODY " * 3000}], "tools": [{"fixture": True}]})
            return AIMessage(content="Synthetic body")
        ModelGateway(events).invoke(call=call, messages=[HumanMessage(content="Different projection")],
            thread_id="fixture", role="primary", stage="fixture", epoch=0)
    start = events.get_latest_event(thread_id="fixture", event_type=EventType.MODEL_CALL_STARTED)
    key = events.load_content(start)["call_id"]
    view = RunView(events.database_path)
    page = view.raw("fixture", key, "request")
    assert page["source"] == "http_json" and page["next_offset"] == 20000
    assert "Different projection" not in page["text"]
    assert view.raw("fixture", key, "request", offset=20000)["text"]
    assert view.records("fixture")["items"][0]["call_id"] == key
    assert view.records("fixture")["items"][0]["created_at"]
    with pytest.raises(LookupError):
        view.raw("other", key, "request")
    ModelGateway(events).invoke(call=lambda: AIMessage(content="Synthetic cached response"), messages=[HumanMessage(content="Synthetic cached input")],
        thread_id="legacy", role="primary", stage="fixture", epoch=0)
    last = events.get_latest_event(thread_id="legacy", event_type=EventType.MODEL_CALL_STARTED)
    legacy_key = events.load_content(last)["call_id"]
    assert view.raw("legacy", legacy_key, "request")["source"] == "legacy_projection"


def test_non_json_and_oversize_do_not_persist_partial_bodies(tmp_path, monkeypatch):
    events = store(tmp_path)
    monkeypatch.setattr("web_agent.observability.http_capture.LIMIT", 32)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"not-json"))) as client:
        install_http_observer(SimpleNamespace(root_client=SimpleNamespace(_client=client), root_async_client=None))
        with capture_scope(events, "fixture", "invalid"):
            client.post("https://fixture.invalid", json={"value": "x" * 100})
    rows = RunView(events.database_path).traces.rows("SELECT data_json FROM observations ORDER BY sequence")
    assert [json.loads(row["data_json"])["state"] for row in rows] == ["too_large", "not_json"]
    assert not list((tmp_path / "blobs").glob("*/*"))


def test_native_thread_without_context_is_not_assigned_to_the_parent_call(tmp_path):
    from threading import Thread
    events = store(tmp_path)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))) as client:
        install_http_observer(SimpleNamespace(root_client=SimpleNamespace(_client=client), root_async_client=None))
        with capture_scope(events, "fixture", "parent"):
            thread = Thread(target=lambda: client.post("https://fixture.invalid", json={"fixture": True}))
            thread.start();thread.join(2)
            assert not thread.is_alive()
    assert not (tmp_path / "trace.sqlite3").exists()


def test_http_error_body_does_not_expand_the_existing_error_persistence_boundary(tmp_path):
    events = store(tmp_path)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401,
            json={"error": {"message": "SYNTHETIC_CREDENTIAL_MARKER"}}))) as client:
        install_http_observer(SimpleNamespace(root_client=SimpleNamespace(_client=client), root_async_client=None))
        with capture_scope(events, "fixture", "http-error"):
            client.post("https://fixture.invalid", json={"fixture": True})
    rows = RunView(events.database_path).traces.rows("SELECT data_json FROM observations WHERE kind='http_response'")
    assert json.loads(rows[0]["data_json"]) == {"attempt": 1, "state": "http_error", "status_code": 401}
    assert all("SYNTHETIC_CREDENTIAL_MARKER" not in path.read_text(encoding="utf-8")
               for path in (tmp_path / "blobs").glob("*/*"))
