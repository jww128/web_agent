"""6B synthetic storage, node observation and HTTP contract checks; no listeners."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph

from web_agent.app.viewer.server import ASSETS, ConsoleApp
from web_agent.context.builders import build_context, primary_request
from web_agent.domain.state import State
from web_agent.models.gateway import ModelGateway
from web_agent.observability.trace import TraceRecorder, attach_trace, note_preflight, note_window, tool_observation
from web_agent.observability.view import RunView
from web_agent.observability.events import EventRecorder
from web_agent.runtime.tool_execution import make_tool_node
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.storage.read_only import ReadOnlyEvents, read_connection
from web_agent.storage.trace import TraceStore
from web_agent.storage.active_run import publish_active, read_active, finish_active, SESSION_ENV
from web_agent.app.launcher.state import StateStore
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.state_projector import StateProjector
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.domain.state import make_initial_state
from web_agent.app.viewer.control import ConsoleControl, ControlConflict


def components(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    return events, RunView(events.database_path)


def call(events, *, thread="fixture-task", response=None, messages=None):
    messages = messages or [SystemMessage(id="system", content="Synthetic system."),
                            HumanMessage(id="task", content="Inspect the fictional SAMPLE-017 record.")]
    ModelGateway(events).invoke(call=lambda: response or AIMessage(content="Synthetic public response.",
        additional_kwargs={"reasoning_content": "SYNTHETIC_PRIVATE_MARKER"}), messages=messages,
        thread_id=thread, role="primary", stage="fixture", epoch=0, model_name="fixture-model")
    record = events.get_latest_event(thread_id=thread, event_type=EventType.MODEL_CALL_STARTED)
    return events.load_content(record)["call_id"]


def test_missing_storage_view_and_status_do_not_create_files(tmp_path):
    path = tmp_path / "not-created/events.sqlite3"
    view = RunView(path)
    assert view.tasks() == {"items": [], "next_offset": None}
    assert view.timeline("fixture")["items"] == []
    assert not path.parent.exists()
    app = ConsoleApp(view=view, state_directory=tmp_path / "no-services")
    assert app.services() == {}
    assert not (tmp_path / "no-services").exists()


def test_query_only_connection_refuses_writes_and_constructor_never_migrates(tmp_path):
    events, view = components(tmp_path)
    identity = call(events)
    with closing(read_connection(events.database_path)) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM events")
    with pytest.raises(PermissionError):
        view.events.append(thread_id="fixture")
    assert view.call("fixture-task", identity)["finish"]["status"] == "succeeded"


def test_request_response_schema_paging_and_private_field_filter(tmp_path):
    events, view = components(tmp_path)
    messages = [SystemMessage(id="s", content="Synthetic system"), HumanMessage(id="u", content="Synthetic input")]
    messages.extend(HumanMessage(id=f"m{i}", content="fixture" * 5000) for i in range(23))
    identity = call(events, messages=messages)
    first = view.call("fixture-task", identity)
    assert len(first["messages"]) == 20 and first["next_offset"] == 20
    assert len(view.call("fixture-task", identity, 20)["messages"]) == 5
    page = view.call_part("fixture-task", identity, "message", 2)
    assert page["next_offset"] == 20000
    rest = view.call_part("fixture-task", identity, "message", 2, page["next_offset"])
    assert len(rest["text"]) > 0
    public = view.call_part("fixture-task", identity, "response")["text"]
    assert "Synthetic public response" in public and "SYNTHETIC_PRIVATE_MARKER" not in public
    assert view.call_part("fixture-task", identity, "tools")["text"] == "[]"
    assert "fixture-model" in view.call_part("fixture-task", identity, "options")["text"]
    with pytest.raises(LookupError):
        view.call("other-task", identity)


def test_missing_and_corrupt_blobs_are_explicit_not_reconstructed(tmp_path):
    events, view = components(tmp_path)
    identity = call(events)
    start = view._start("fixture-task", identity)
    request = json.loads(events.blob_store.get_text(start["request_ref"]))
    digest = request["message_refs"][0][7:]
    (tmp_path / "blobs" / digest[:2] / digest[2:]).unlink()
    assert view.call("fixture-task", identity)["messages"][0]["state"] == "missing"
    with pytest.raises(ValueError):
        view.events.blob_store.get_text("sha256:../../elsewhere")
    digest = request["message_refs"][1][7:]
    (tmp_path / "blobs" / digest[:2] / digest[2:]).write_text("synthetic corruption", encoding="utf-8")
    assert view.call("fixture-task", identity)["messages"][1]["state"] == "missing"


def test_started_only_call_stays_unknown_without_replay(tmp_path):
    events, view = components(tmp_path)
    with pytest.raises(TypeError):
        ModelGateway(events).invoke(call=lambda: None, messages=[HumanMessage(content="Synthetic input")],
            thread_id="fixture", role="primary", stage="fixture", epoch=0)
    row = view.calls("fixture")["items"][0]
    assert view.call("fixture", row["call_id"])["finish"] is None
    assert "未知" in view.call_part("fixture", row["call_id"], "response")["text"]


def test_node_attempts_and_model_source_manifest_are_independent_of_commit_identity(tmp_path):
    events, view = components(tmp_path)
    recorder = TraceRecorder(events)
    def run(state, config):
        request = build_context(state)
        request = primary_request(state, request, {})
        call(events, thread=config["configurable"]["thread_id"], messages=request)
        return {"success": True}
    wrapped = recorder.wrap("fixture_node", RunnableLambda(run))
    state = {"messages": [SystemMessage(id="s", content="Synthetic system"), HumanMessage(id="u", content="Synthetic input")]}
    for _ in range(2):
        assert wrapped.invoke(state, {"configurable": {"thread_id": "fixture"}})["success"]
    rows = view.traces.page("fixture")
    starts = [row for row in rows if row["kind"] == "node_started"]
    assert len(starts) == 2 and starts[0]["node_execution_id"] != starts[1]["node_execution_id"]
    identity = view.calls("fixture")["items"][0]["call_id"]
    detail = view.call("fixture", identity)
    assert detail["node_execution_id"] == starts[0]["node_execution_id"]
    assert [row["source"] for row in detail["manifest"]["messages"]] == ["system_prefix", "task_prefix"]
    assert [step["kind"] for step in detail["manifest"]["steps"]] == ["context_build", "request_projection"]
    raw = json.dumps(rows)
    assert "Synthetic input" not in raw and "SYNTHETIC_PRIVATE_MARKER" not in raw


def test_graph_wrapper_preserves_compilation_state_and_exception_types(tmp_path):
    events, view = components(tmp_path)
    builder = StateGraph(State)
    builder.add_node("fixture", lambda state: {"success": True})
    builder.add_edge("fixture", END)
    builder.set_entry_point("fixture")
    attach_trace(builder, TraceRecorder(events))
    graph = builder.compile(checkpointer=False)
    assert graph.invoke({}, {"configurable": {"thread_id": "fixture"}})["success"]
    assert view.task("fixture")["graph"]["nodes"] == ["fixture"]
    recorder = TraceRecorder(events)
    def fail(state):
        raise LookupError("SYNTHETIC_EXCEPTION_BODY")
    with pytest.raises(LookupError):
        recorder.wrap("failed", RunnableLambda(fail)).invoke({}, {"configurable": {"thread_id": "fixture"}})
    rows = view.traces.page("fixture")
    assert any(row["kind"] == "node_failed" and row["data"]["error_type"] == "LookupError" for row in rows)
    assert "SYNTHETIC_EXCEPTION_BODY" not in json.dumps(rows)


def test_optional_observation_failure_does_not_change_result_or_core_commit(tmp_path, caplog):
    events, view = components(tmp_path)
    class Failing:
        def append(self, **kwargs):
            raise OSError("SYNTHETIC_PRIVATE_ERROR")
    recorder = TraceRecorder(events, store=Failing())
    identity = []
    def run(state):
        identity.append(call(events))
        return {"success": True}
    assert recorder.wrap("fixture", RunnableLambda(run)).invoke({}, {"configurable": {"thread_id": "fixture-task"}})["success"]
    assert view.call("fixture-task", identity[0])["finish"]["status"] == "succeeded"
    assert view.task("fixture-task")["health"]["error_type"] == "OSError"
    assert "SYNTHETIC_PRIVATE_ERROR" not in caplog.text


def test_tool_dispatch_and_reuse_are_distinct_and_errors_propagate(tmp_path):
    events, view = components(tmp_path)
    recorder = TraceRecorder(events)
    def run(state):
        for reused in (False, True):
            with tool_observation({"name": "fixture_read", "id": "fixture-call"}, reused=reused):
                pass
        return {}
    recorder.wrap("fixture", RunnableLambda(run)).invoke({}, {"configurable": {"thread_id": "fixture"}})
    assert [row["kind"] for row in view.traces.page("fixture") if row["kind"].startswith("tool_")] == ["tool_started", "tool_returned", "tool_reused"]


def test_bounded_merged_cursor_has_no_gaps_or_duplicates(tmp_path):
    events, view = components(tmp_path)
    trace = TraceStore(tmp_path / "trace.sqlite3")
    for index in range(17):
        events.append(thread_id="fixture", event_type=EventType.CHECKPOINT,
                      content={"schema_version": 1}, dedupe_key=f"fixture-{index}")
        trace.append(thread_id="fixture", run_id="run", node_execution_id="node", kind="node_started", data={"node": "fixture"})
    ids, cursor = [], None
    for _ in range(15):
        page = view.timeline("fixture", cursor, limit=3)
        assert len(page["items"]) <= 3
        ids.extend(item["id"] for item in page["items"])
        cursor = page["cursor"]
        if not page["has_more"]:
            break
    assert len(ids) == len(set(ids)) == 34
    assert view.timeline("other", limit=3)["items"] == []
    with pytest.raises(ValueError):
        view.timeline("fixture", "not-a-cursor")


def test_task_pages_merge_core_and_trace_before_limiting(tmp_path):
    events, view = components(tmp_path)
    trace = TraceStore(tmp_path / "trace.sqlite3")
    for index in range(60):
        events.append(thread_id=f"core-{index}", event_type=EventType.CHECKPOINT, content={}, dedupe_key="fixture")
        trace.append(thread_id=f"trace-{index}", run_id="run", node_execution_id="node", kind="node_started", data={})
    ids = []
    for offset in (0, 50, 100):
        ids.extend(row["thread_id"] for row in view.tasks(offset)["items"])
    assert len(ids) == len(set(ids)) == 120


@pytest.mark.parametrize("asset", list(ASSETS))
def test_static_assets_are_local_only_and_do_not_touch_storage(asset):
    status, headers, body = ConsoleApp(demo=True).request("GET", asset, {"Host": "127.0.0.1:8787"})
    assert status == 200 and body and "frame-ancestors 'none'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize("headers,method,path,expected", [
    ({"Host": "outside.example"}, "GET", "/api/info", 403),
    ({"Host": "127.0.0.1:8787", "Origin": "https://outside.example"}, "GET", "/api/info", 403),
    ({"Host": "127.0.0.1:8787", "Sec-Fetch-Site": "cross-site"}, "GET", "/api/info", 403),
    ({"Host": "127.0.0.1:8787"}, "POST", "/api/task", 405),
    ({"Host": "127.0.0.1:8787"}, "GET", "/../.env", 404),
])
def test_console_only_accepts_local_read_only_routes(headers, method, path, expected):
    assert ConsoleApp(demo=True).request(method, path, headers)[0] == expected


def test_http_contract_and_missing_record_errors_are_structured(tmp_path):
    events, view = components(tmp_path)
    identity = call(events)
    app = ConsoleApp(view=view)
    headers = {"Host": "127.0.0.1:8787"}
    status, _, raw = app.request("GET", f"/api/call?thread_id=fixture-task&call_id={identity}", headers)
    assert status == 200 and json.loads(raw)["call_id"] == identity
    assert app.request("GET", "/api/call?thread_id=other&call_id=unknown", headers)[0] == 404
    assert app.request("GET", "/api/part?thread_id=fixture-task&call_id=" + identity + "&part=unknown", headers)[0] == 400


def test_budget_and_window_observations_capture_decisions_without_message_bodies(tmp_path):
    events, view = components(tmp_path)
    before = [SystemMessage(id="s", content="SYNTHETIC_SYSTEM"), HumanMessage(id="u", content="SYNTHETIC_TASK"),
              HumanMessage(id="old", content="SYNTHETIC_REMOVED_BODY")]
    def run(state):
        note_preflight(SimpleNamespace(tokens=100, guard_tokens=120, method="fixture"), 200, "fixture")
        note_window(before, before[:2], {"estimated_input": 100, "input_guard_tokens": 120, "input_budget": 200, "stop_reason": None})
        return {}
    TraceRecorder(events).wrap("fixture", RunnableLambda(run)).invoke({}, {"configurable": {"thread_id": "fixture"}})
    rows = view.traces.page("fixture")
    budget = next(row["data"] for row in rows if row["kind"] == "request_preflight")
    window = next(row["data"] for row in rows if row["kind"] == "context_window_prepared")
    assert budget["passed"] is True and window["removed_ids"] == ["old"]
    assert "SYNTHETIC_REMOVED_BODY" not in json.dumps(rows)


def test_corrupt_optional_journal_does_not_hide_existing_model_records(tmp_path):
    events, view = components(tmp_path)
    identity = call(events)
    (tmp_path / "trace.sqlite3").write_text("SYNTHETIC_CORRUPT_JOURNAL", encoding="utf-8")
    assert view.tasks()["items"][0]["thread_id"] == "fixture-task"
    assert view.task("fixture-task")["health"] is not None
    assert view.call("fixture-task", identity)["finish"]["status"] == "succeeded"
    assert view.timeline("fixture-task")["items"]


def test_clock_rollback_does_not_skip_sequence_positions(tmp_path):
    events, view = components(tmp_path)
    for index in range(3):
        events.append(thread_id="fixture", event_type=EventType.CHECKPOINT, content={}, dedupe_key=str(index))
    with sqlite3.connect(events.database_path) as connection:
        connection.execute("UPDATE events SET created_at='2000-01-01T00:00:00Z' WHERE sequence=2")
    cursor, positions = None, []
    for _ in range(3):
        page = view.timeline("fixture", cursor, 1)
        positions.extend(row["sequence"] for row in page["items"])
        cursor = page["cursor"]
    assert positions == [1, 2, 3]


def test_message_comparison_fingerprint_covers_full_text_and_protocol_fields(tmp_path):
    events, view = components(tmp_path)
    prefix = "same prefix" * 400
    left = call(events, messages=[HumanMessage(content=prefix + "left")])
    right = call(events, messages=[HumanMessage(content=prefix + "right")])
    first = view.call("fixture-task", left)["messages"][0]
    second = view.call("fixture-task", right)["messages"][0]
    assert first["text"] == second["text"] and first["content_hash"] != second["content_hash"]


@pytest.mark.parametrize("mode", ["dispatch", "compatibility", "mismatch"])
def test_actual_tool_adapter_links_dispatch_but_not_compatibility_or_invalid_reuse(tmp_path, mode):
    events, view = components(tmp_path)
    @tool
    def fixture_echo(value: int) -> str:
        """Return a synthetic fixture value."""
        return str(value)
    if mode == "mismatch":
        events.append(thread_id="fixture", event_type=EventType.CHECKPOINT, content={}, dedupe_key="tool-result:fixture-call")
    fallback = (lambda request, execute: ToolMessage(content="synthetic compatibility", tool_call_id="fixture-call")) if mode == "compatibility" else None
    builder = StateGraph(State)
    builder.add_node("tool", make_tool_node([fixture_echo], events=events, recorder=EventRecorder(events), fallback=fallback))
    builder.set_entry_point("tool")
    builder.add_edge("tool", END)
    attach_trace(builder, TraceRecorder(events))
    graph = builder.compile(checkpointer=False)
    state = {"messages": [AIMessage(id="fixture-ai", content="", tool_calls=[{"name": "fixture_echo", "args": {"value": 1}, "id": "fixture-call"}])]}
    if mode == "mismatch":
        with pytest.raises(ValueError):
            graph.invoke(state, {"configurable": {"thread_id": "fixture"}})
    else:
        graph.invoke(state, {"configurable": {"thread_id": "fixture"}})
    kinds = [row["kind"] for row in view.traces.page("fixture")]
    assert ("tool_started" in kinds) is (mode == "dispatch")
    assert "tool_reused" not in kinds


def test_missing_history_source_never_becomes_a_different_final_request(tmp_path):
    events, view = components(tmp_path)
    messages = [SystemMessage(id="s", content="Synthetic system"), HumanMessage(id="u", content="Synthetic task"),
                HumanMessage(id="h1", content="SYNTHETIC_ARCHIVED_MESSAGE"), HumanMessage(id="h2", content="Synthetic tail")]
    archive = _HistoryArchiveStore(events).archive(thread_id="fixture-task", archive_key="fixture", messages=messages, keep_recent=0)
    reference = {"archive_event_id": archive.event_id, "message_id": "h1"}
    prepared = _HistoryMessageCodec(events).prepare(thread_id="fixture-task", message=HumanMessage(
        id="history", content="", additional_kwargs={"history_reference": reference}))
    identity = call(events, messages=[*messages[:2], prepared])
    assert view.call("fixture-task", identity)["messages"][2]["state"] == "available"
    source = events.load_content(archive)["entries"][0]["body_ref"][7:]
    (tmp_path / "blobs" / source[:2] / source[2:]).unlink()
    assert view.call("fixture-task", identity)["messages"][2]["state"] == "missing"


def test_active_marker_lifecycle_and_missing_marker_have_no_history_fallback(tmp_path):
    directory=tmp_path / "marker"
    assert read_active(directory) is None and not directory.exists()
    assert publish_active(directory, None, "fixture", "run", pid=900) is False
    assert not directory.exists()
    assert publish_active(directory, "a"*32, "fixture", "run", pid=900)
    assert read_active(directory)["status"] == "running"
    assert not finish_active(directory, "b"*32, pid=900)
    assert not finish_active(directory, "a"*32, pid=901)
    assert not finish_active(directory, "a"*32, run_id="other", pid=900)
    assert read_active(directory)["status"] == "running"
    assert finish_active(directory, "a"*32, run_id="run", pid=900)
    assert read_active(directory)["status"] == "finished"


@pytest.mark.parametrize("case", ["current", "dead", "unverified", "session_changed", "pid_changed", "finished", "legacy"])
def test_current_task_requires_live_identity_and_exact_session_without_history_reads(tmp_path, case):
    runtime=tmp_path / "runtime"
    registry=StateStore(tmp_path / "services")
    state=registry.load()
    state["services"]["agent"]={"identity":{"pid":900,"created":"fixture-created","executable":"fixture-python"},"session_id":"a"*32}
    if case=="legacy":
        state["services"]["agent"].pop("session_id")
    registry.save(state)
    publish_active(runtime, "b"*32 if case=="session_changed" else "a"*32, "fixture-current", "fixture-run", pid=901 if case=="pid_changed" else 900)
    if case=="finished":
        finish_active(runtime,"a"*32,pid=900)
    class SpyView:
        events=SimpleNamespace(database_path=runtime / "events.sqlite3")
        def tasks(self,*args):
            pytest.fail("current-task discovery scanned history")
        def task(self,*args):
            pytest.fail("current-task discovery loaded task contents")
    liveness=lambda identity:False if case=="dead" else None if case=="unverified" else True
    app=ConsoleApp(view=SpyView(),state_directory=registry.directory,liveness=liveness)
    info=app.info()
    assert (info["active_task"] is not None) is (case=="current")
    if case=="current":
        assert info["active_task"]=={"thread_id":"fixture-current","run_id":"fixture-run","pid":900}
    assert not (runtime / "events.sqlite3").exists()


def test_live_request_guard_refuses_finished_or_replaced_task_before_reading_body(tmp_path):
    runtime=tmp_path / "runtime";registry=StateStore(tmp_path / "services")
    state=registry.load();state["services"]["agent"]={"identity":{"pid":900,"created":"fixture","executable":"fixture"},"session_id":"a"*32};registry.save(state)
    publish_active(runtime,"a"*32,"fixture-current","fixture-run",pid=900)
    reads=[]
    class View:
        events=SimpleNamespace(database_path=runtime / "events.sqlite3")
        def task(self,thread):
            reads.append(thread);return {}
    app=ConsoleApp(view=View(),state_directory=registry.directory,liveness=lambda identity:True)
    headers={"Host":"127.0.0.1:8787"}
    assert app.request("GET","/api/task?thread_id=old-task&live_run_id=fixture-run",headers)[0]==404
    assert reads==[]
    assert app.request("GET","/api/task?thread_id=fixture-current&live_run_id=fixture-run",headers)[0]==200
    finish_active(runtime,"a"*32,pid=900)
    assert app.request("GET","/api/task?thread_id=fixture-current&live_run_id=fixture-run",headers)[0]==404
    assert reads==["fixture-current"]
    assert app.request("GET","/api/task?thread_id=explicit-history",headers)[0]==200
    assert reads[-1]=="explicit-history"


@pytest.mark.parametrize("next_node", [None, "fixture-next"])
def test_terminal_checkpoint_closes_only_its_own_running_marker(tmp_path, monkeypatch, next_node):
    monkeypatch.setenv(SESSION_ENV,"a"*32)
    events,view=components(tmp_path)
    persistence=NodePersistence(NodeOutputRecorder(EventRecorder(events)),StateProjector(),CheckpointStore(events),ContextSnapshotStore(events.blob_store))
    recorder=TraceRecorder(events)
    state=make_initial_state(target="fixture",goal="synthetic",messages=[SystemMessage(id="s",content="Synthetic system"),HumanMessage(id="u",content="Synthetic input")])
    def commit(state):
        assert read_active(tmp_path)["status"]=="running"
        return persistence.commit(thread_id="fixture",node_name="fixture",state_before=state,update={"success":True},next_node_resolver=fixed_next_node(next_node))
    recorder.wrap("fixture",RunnableLambda(commit)).invoke(state,{"configurable":{"thread_id":"fixture"}})
    assert read_active(tmp_path)["status"]==("finished" if next_node is None else "running")


def test_worker_exit_clears_its_marker_without_stopping_other_processes(tmp_path,monkeypatch):
    from web_agent.app.launcher import agent_worker
    monkeypatch.setenv(SESSION_ENV,"a"*32)
    publish_active(tmp_path,"a"*32,"fixture","run")
    monkeypatch.setattr("web_agent.app.paths.DEFAULT_PATHS",SimpleNamespace(runtime_directory=tmp_path))
    monkeypatch.setattr("web_agent.app.launcher.windows.NativeWindows",lambda:SimpleNamespace(listen_for_interrupt=lambda:None))
    monkeypatch.setattr("web_agent.app.cli.main",lambda:0)
    assert agent_worker.main()==0
    assert read_active(tmp_path)["status"]=="finished"


class ControlLauncher:
    def __init__(self):
        self.calls = []
        self.error = None
        self.code = 0

    def run(self, arguments, *, background, on_claim):
        on_claim()
        self.calls.append(("run", arguments, background))
        if self.error:
            raise self.error
        return self.code

    def stop(self, *, agent_only):
        self.calls.append(("stop", agent_only))
        if self.error:
            raise self.error


def control_fixture():
    launcher, jobs = ControlLauncher(), []
    return launcher, jobs, ConsoleControl(launcher, dispatch=jobs.append)


def test_control_new_task_arguments_are_noninteractive_and_never_in_status():
    from web_agent.app.cli import _make_parser
    launcher, jobs, control = control_fixture()
    payload = {"target": "--resume", "tip": "--fixture"}
    assert control.submit("start", payload)["phase"] == "starting"
    with pytest.raises(ControlConflict):
        control.submit("start", payload)
    jobs.pop()()
    parsed = _make_parser().parse_args(launcher.calls[0][1])
    assert parsed.target == "--resume" and parsed.tip == "--fixture" and parsed.resume is None
    assert launcher.calls[0][2] is True
    assert "--fixture" not in json.dumps(control.snapshot())
    assert control.snapshot()["phase"] == "ended"
    control.submit("start", {"target": "fixture", "tip": ""})
    jobs.pop()()
    assert _make_parser().parse_args(launcher.calls[-1][1]).tip == ""


@pytest.mark.parametrize("payload", [None, [], {}, {"target": " ", "tip": ""},
    {"target": "fixture", "tip": None}, {"target": "f\0", "tip": ""},
    {"target": "f", "tip": "a" * 16001}, {"target": "f", "tip": "", "hint": "unused"},
    {"target": "f", "tip": "", "resume": "fixture"}])
def test_control_rejects_invalid_or_unimplemented_inputs(payload):
    launcher, jobs, control = control_fixture()
    with pytest.raises(ValueError):
        control.submit("start", payload)
    assert jobs == [] and launcher.calls == []


@pytest.mark.parametrize("action,only", [("end-agent", True), ("stop-all", False)])
def test_control_stop_actions_and_busy_gate(action, only):
    launcher, jobs, control = control_fixture()
    control.submit(action, {})
    with pytest.raises(ControlConflict):
        control.submit("stop-all", {})
    with pytest.raises(ControlConflict):
        control.submit("start", {"target": "fixture", "tip": ""})
    jobs.pop()()
    assert launcher.calls == [("stop", only)]
    assert control.snapshot()["phase"] == "stopped"


def test_immediate_stop_waits_for_start_claim_and_does_not_overwrite_stop_result():
    from threading import Event, Thread
    launcher, jobs, control = control_fixture()
    claimed, stopped = Event(), Event()
    def run(arguments, *, background, on_claim):
        claimed.set()
        on_claim()
        assert stopped.wait(2)
        raise RuntimeError("synthetic cancellation")
    def stop(*, agent_only):
        assert claimed.is_set()
        stopped.set()
    launcher.run, launcher.stop = run, stop
    control.submit("start", {"target": "fixture", "tip": ""})
    control.submit("end-agent", {})
    # Start the stop worker first: it cannot act until the run claims ownership.
    stop_thread = Thread(target=jobs[1])
    stop_thread.start()
    jobs[0]()
    stop_thread.join(2)
    assert not stop_thread.is_alive()
    assert control.snapshot() == {"phase": "stopped", "error": None, "exit_code": None,
                                  "run_busy": False, "stop_busy": False}


def test_control_failure_returns_only_error_category_and_allows_retry():
    launcher, jobs, control = control_fixture()
    launcher.error = OSError("SYNTHETIC_PRIVATE_INPUT")
    control.submit("start", {"target": "fixture", "tip": ""})
    jobs.pop()()
    assert control.snapshot()["error"] == "OSError"
    assert "SYNTHETIC_PRIVATE_INPUT" not in json.dumps(control.snapshot())
    launcher.error = None
    control.submit("stop-all", {})
    jobs.pop()()
    assert control.snapshot()["phase"] == "stopped"


def test_control_dispatch_failure_releases_gates():
    launcher, _, control = control_fixture()
    def failed(job):
        raise RuntimeError("fixture dispatch failure")
    control._dispatch = failed
    with pytest.raises(RuntimeError):
        control.submit("start", {"target": "fixture", "tip": ""})
    assert control.snapshot()["run_busy"] is False
    assert control.snapshot()["error"] == "DispatchError"


def test_control_api_origin_token_validation_and_demo_isolation():
    launcher, jobs, control = control_fixture()
    app = ConsoleApp(control=control)
    headers = {"Host": "127.0.0.1:8787", "Origin": "http://127.0.0.1:8787",
               "Content-Type": "application/json", "X-Console-Token": app.control_token}
    route, body = "/api/control/start", b'{"target":"fixture","tip":""}'
    for patch in ({"Origin": "https://outside.example"}, {"Origin": ""},
                  {"X-Console-Token": "invalid"}, {"X-Console-Token": "无效"}, {"Host": "outside.example"},
                  {"Sec-Fetch-Site": "cross-site"}):
        assert app.request("POST", route, {**headers, **patch}, body)[0] == 403
    for invalid in (b"[]", b"invalid", b"\xff", b"x" * 32769):
        assert app.request("POST", route, headers, invalid)[0] == 400
    assert app.request("POST", route, {**headers, "Content-Type": "text/plain"}, body)[0] == 400
    assert app.request("GET", route, headers)[0] == 404
    assert app.request("POST", route, headers, body)[0] == 202
    assert app.request("POST", route, headers, body)[0] == 409
    assert len(jobs) == 1 and launcher.calls == []
    assert app.info()["read_only"] is False
    demo = ConsoleApp(demo=True, control=control)
    assert demo.info()["control_token"] is None
    assert demo.request("POST", route, headers, body)[0] == 405


@pytest.mark.parametrize("length,payload,status", [("2", b"{}", 202), ("40000", b"", 400),
    ("bad", b"", 400), ("-1", b"", 400), ("2", b"{", 400)])
def test_post_handler_reads_only_bounded_complete_body_without_socket(length, payload, status):
    from io import BytesIO
    from web_agent.app.viewer.server import make_handler
    launcher, jobs, control = control_fixture()
    app = ConsoleApp(control=control)
    handler = make_handler(app).__new__(make_handler(app))
    handler.headers = {"Host": "127.0.0.1:8787", "Origin": "http://127.0.0.1:8787",
        "Content-Type": "application/json", "X-Console-Token": app.control_token, "Content-Length": length}
    handler.path = "/api/control/end-agent"
    handler.connection = SimpleNamespace(settimeout=lambda timeout: None)
    handler.rfile, handler.wfile = BytesIO(payload), BytesIO()
    statuses = []
    handler.send_response = handler.send_error = statuses.append
    handler.send_header = lambda *args: None
    handler.end_headers = lambda: None
    handler.do_POST()
    assert statuses == [status]
    assert len(jobs) == (1 if status == 202 else 0)


@pytest.mark.parametrize("mode,enabled", [("control", True), ("demo", False),
                                         ("read-only", False), ("custom-runtime", False)])
def test_console_entry_wires_control_without_real_services_or_listener(tmp_path, monkeypatch, mode, enabled):
    from contextlib import contextmanager
    from web_agent.app.viewer import server
    from web_agent.app.launcher import windows
    apps = []
    backend = SimpleNamespace(alive=lambda identity: False)
    def native_backend():
        assert mode != "demo"
        return backend
    monkeypatch.setattr(windows, "WindowsBackend", native_backend)
    monkeypatch.setattr(server, "RunView", lambda path: None)
    monkeypatch.setattr(server, "make_handler", lambda app: apps.append(app) or "synthetic-handler")
    @contextmanager
    def listener(address, handler):
        assert address == ("127.0.0.1", 8787) and handler == "synthetic-handler"
        yield SimpleNamespace(serve_forever=lambda **kwargs: None)
    monkeypatch.setattr(server, "ThreadingHTTPServer", listener)
    config = tmp_path / "launch.toml"
    config.write_text("rag_port = 18091\n", encoding="utf-8")
    argv = ["--state-dir", str(tmp_path / "registry"), "--config", str(config)]
    if mode in {"demo", "read-only"}:
        argv += ["--" + mode]
    elif mode == "custom-runtime":
        argv += ["--runtime-directory", str(tmp_path / "synthetic-records")]
    assert server.main(argv) == 0
    assert (apps[0].control is not None) == enabled
    if enabled:
        assert apps[0].control.launcher.config.rag_port == 18091
    assert not (tmp_path / "registry").exists()
