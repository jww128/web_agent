"""6B-2 synthetic immutable sources and exact tool joins; no real records/I/O."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from web_agent.app.viewer.server import ConsoleApp
from web_agent.models.gateway import ModelGateway
from web_agent.observability.events import EventRecorder
from web_agent.observability.view import RunView
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.storage.history.archive import _HistoryArchiveStore


def stores(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    return events, RunView(events.database_path)


def model_call(events, *, thread="fixture", response=None, messages=None, summary=None):
    response = response if response is not None else AIMessage(id="fixture-response", content="Synthetic response")
    ModelGateway(events).invoke(call=lambda: response,
        messages=messages or [SystemMessage(id="s", content="Synthetic system"), HumanMessage(id="u", content="Synthetic task")],
        thread_id=thread, role="primary", stage="fixture", epoch=0, model_name="fixture-model", summary_ref=summary)
    row = events.get_latest_event(thread_id=thread, event_type=EventType.MODEL_CALL_STARTED)
    return events.load_content(row)["call_id"]


def archive(events, key, messages, thread="fixture"):
    return _HistoryArchiveStore(events).archive(thread_id=thread, archive_key=key,
        messages=[SystemMessage(id="s", content="Synthetic system"), HumanMessage(id="u", content="Synthetic task"), *messages], keep_recent=0)


def test_tool_result_is_linked_by_exact_occurrence_and_thread(tmp_path):
    events, view = stores(tmp_path)
    response = AIMessage(id="ai-1", content="", tool_calls=[{"id": "tool-1", "name": "fixture_lookup", "args": {"value": 3}}])
    key = model_call(events, response=response)
    recorder = EventRecorder(events)
    recorder.record_message(thread_id="fixture", message=response)
    pending = view.call_tools("fixture", key)
    assert pending["items"][0]["result"]["available"] is False
    recorder.record_message(thread_id="other", message=ToolMessage(id="wrong-thread", name="fixture_lookup", content="WRONG_THREAD", tool_call_id="tool-1"))
    assert view.call_tools("fixture", key)["items"][0]["result"]["available"] is False
    recorder.record_message(thread_id="fixture", message=ToolMessage(id="result", name="fixture_lookup", content="SYNTHETIC_RESULT " * 3000, tool_call_id="tool-1"))
    result = view.call_tools("fixture", key)["items"][0]
    assert result["name"] == "fixture_lookup" and result["args"] == {"value": 3}
    assert result["result"]["available"] is True and result["result"]["next_offset"] == 20000
    assert "WRONG_THREAD" not in json.dumps(result)
    assert view.tool("fixture", "tool-1", 20000)["text"]


@pytest.mark.parametrize("mode", ["wrong-name", "duplicate-id", "wrong-message", "wrong-type"])
def test_invalid_tool_associations_remain_unknown(tmp_path, mode):
    events, view = stores(tmp_path)
    response = AIMessage(id="ai-1", content="", tool_calls=[{"id": "tool-1", "name": "fixture_lookup", "args": {}}])
    if mode == "duplicate-id":
        response.tool_calls.append({"id": "tool-1", "name": "fixture_lookup", "args": {}})
    key = model_call(events, response=response)
    recorder = EventRecorder(events)
    if mode == "wrong-message":
        recorder.record_message(thread_id="fixture", message=AIMessage(id="different-ai", content="", tool_calls=response.tool_calls))
    if mode == "wrong-type":
        events.append(thread_id="fixture", event_type=EventType.CHECKPOINT, content={"body": "WRONG_RESULT"},
            metadata={"tool_call_id": "tool-1", "tool_name": "fixture_lookup"}, dedupe_key="tool-result:tool-1")
    else:
        recorder.record_message(thread_id="fixture", message=ToolMessage(id="result", content="WRONG_RESULT",
            name="other_name" if mode == "wrong-name" else "fixture_lookup", tool_call_id="tool-1"))
    for item in view.call_tools("fixture", key)["items"]:
        assert not item["result"] or item["result"]["available"] is False
        assert "WRONG_RESULT" not in json.dumps(item)


def test_no_tool_call_and_no_model_response_have_distinct_states(tmp_path):
    events, view = stores(tmp_path)
    key = model_call(events)
    assert view.call_tools("fixture", key) == {"items": [], "next_offset": None, "state": "recorded"}
    with pytest.raises(LookupError):
        view.tool("fixture", "absent")
    with pytest.raises(LookupError):
        view.call_tools("other", key)


def source_fixture(events):
    first = archive(events, "input", [HumanMessage(id="source", content="SYNTHETIC_OLD_VERSION " * 1400),
                                     AIMessage(id="other", content="Synthetic retained source")])
    ref = {"archive_event_id": first.event_id, "message_id": "source"}
    summary = AIMessage(id="summary", content="Synthetic compressed summary", additional_kwargs={
        "history_sources": [ref], "summary_version": {"input_archive_event_id": first.event_id, "previous_summary": None}})
    second = archive(events, "summary", [summary])
    return ref, {"archive_event_id": second.event_id, "message_id": "summary"}


def test_summary_source_reads_original_version_and_paginates_body(tmp_path):
    events, view = stores(tmp_path)
    old, summary = source_fixture(events)
    key = model_call(events, summary=summary)
    archive(events, "later", [HumanMessage(id="source", content="SYNTHETIC_NEW_VERSION")])
    roots = view.source("fixture", key)
    assert roots["items"][0]["reference"] == summary
    page = view.source("fixture", key, path="0")
    assert page["text"] == "Synthetic compressed summary" and page["window_available"] is True
    child = view.source("fixture", key, path=page["sources"][0]["path"])
    assert child["reference"] == old and child["next_offset"] == 20000
    assert "SYNTHETIC_NEW_VERSION" not in child["text"]
    assert view.source("fixture", key, path="0.0", offset=20000)["text"]
    window = view.source("fixture", key, path="0", mode="window", item=2)
    assert window["segment"] == "被压缩段" and window["text"].startswith("SYNTHETIC_OLD_VERSION")
    assert "data" not in window and "additional_kwargs" not in window


def test_message_sources_are_anchored_to_selected_request(tmp_path):
    events, view = stores(tmp_path)
    old, _ = source_fixture(events)
    message = HumanMessage(id="cited", content="Synthetic current paragraph", additional_kwargs={"history_sources": [old]})
    key = model_call(events, messages=[message])
    assert view.call("fixture", key)["messages"][0]["has_sources"] is True
    assert view.source("fixture", key, origin="message:0")["items"][0]["reference"] == old
    with pytest.raises(ValueError):
        view.source("fixture", key, origin="message:10")
    with pytest.raises(LookupError):
        view.source("fixture", key, origin="message:0", path="1")
    with pytest.raises(ValueError):
        view.source("fixture", key, path=".".join(["0"] * 17))


def test_missing_cross_thread_or_future_sources_do_not_fall_back(tmp_path, monkeypatch):
    events, view = stores(tmp_path)
    _, summary = source_fixture(events)
    key = model_call(events, thread="other", summary=summary)
    assert view.source("other", key, path="0")["state"] == "missing"
    key = model_call(events, summary=summary)
    original = view._source_start
    monkeypatch.setattr(view, "_source_start", lambda *args: (original(*args)[0], 0))
    assert view.source("fixture", key, path="0")["reason"] == "outside_committed_range"
    monkeypatch.setattr(view, "_source_start", original)
    entry = events.load_content(events.get_event(summary["archive_event_id"]))["entries"][0]["body_ref"][7:]
    (tmp_path / "blobs" / entry[:2] / entry[2:]).unlink()
    assert view.source("fixture", key, path="0")["state"] == "missing"


def test_source_and_tool_queries_are_read_only_local_and_filtered(tmp_path):
    events, view = stores(tmp_path)
    _, summary = source_fixture(events)
    key = model_call(events, summary=summary)
    app = ConsoleApp(view=view)
    headers = {"Host": "127.0.0.1:8787"}
    assert app.request("GET", f"/api/source?thread_id=fixture&call_id={key}&path=0", headers)[0] == 200
    assert app.request("GET", f"/api/call-tools?thread_id=fixture&call_id={key}", headers)[0] == 200
    assert app.request("POST", f"/api/source?thread_id=fixture&call_id={key}", headers)[0] == 405
    assert app.request("GET", f"/api/source?thread_id=other&call_id={key}", headers)[0] == 404


def test_previous_summary_and_source_lists_keep_stable_pagination(tmp_path):
    events, view = stores(tmp_path)
    messages = [HumanMessage(id=f"source-{index}", content=f"Synthetic paragraph {index}") for index in range(25)]
    original = archive(events, "many", messages)
    refs = [{"archive_event_id": original.event_id, "message_id": message.id} for message in messages]
    summary = AIMessage(id="summary-many", content="Synthetic summary", additional_kwargs={
        "history_sources": refs, "summary_version": {"previous_summary": refs[0]}})
    stored = archive(events, "summary-many", [summary])
    key = model_call(events, summary={"archive_event_id": stored.event_id, "message_id": summary.id})
    page = view.source("fixture", key, path="0")
    assert len(page["sources"]) == 20 and page["next_sources_offset"] == 20
    assert page["sources"][0]["label"] == "上一版摘要"
    tail = view.source("fixture", key, path="0", sources_offset=20)
    assert len(tail["sources"]) == 5 and tail["next_sources_offset"] is None
    assert view.source("fixture", key, path=tail["sources"][-1]["path"])["text"] == "Synthetic paragraph 24"


def test_window_reference_resolves_canonical_source_without_writing(tmp_path):
    events, view = stores(tmp_path)
    old = archive(events, "old", [HumanMessage(id="original", content="Synthetic original")])
    reference = {"archive_event_id": old.event_id, "message_id": "original"}
    recalled = HumanMessage(id="alias", content="", additional_kwargs={"history_reference": reference})
    saved_window = archive(events, "referenced-window", [recalled])
    summary = AIMessage(id="summary-window", content="Synthetic summary", additional_kwargs={
        "summary_version": {"input_archive_event_id": saved_window.event_id}})
    saved_summary = archive(events, "saved-summary", [summary])
    key = model_call(events, summary={"archive_event_id": saved_summary.event_id, "message_id": summary.id})
    page = view.source("fixture", key, path="0", mode="window", item=2)
    assert page["text"] == "Synthetic original" and page["segment"] == "被压缩段"


def test_tool_body_uses_existing_history_filter_and_missing_result_stays_unknown(tmp_path):
    events, view = stores(tmp_path)
    events.append(thread_id="fixture", event_type=EventType.TOOL_CALL,
        content={"name": "read_history", "args": {}}, metadata={"tool_call_id": "fixture-read"}, dedupe_key="fixture-declaration")
    events.append(thread_id="fixture", event_type=EventType.TOOL_RESULT, dedupe_key="tool-result:fixture-read",
        content=json.dumps({"data": {"section": "tool_requests", "reference": "fixture-reference", "placeholder": "SYNTHETIC_PRIVATE_MARKER"}}),
        metadata={"tool_call_id": "fixture-read", "tool_name": "read_history", "status": "success"})
    result = view.tool("fixture", "fixture-read")
    assert "SYNTHETIC_PRIVATE_MARKER" not in result["text"]
    assert "restart_from_first_page" in result["text"]
