import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from web_agent.runtime.rollback.summary import SUMMARY_SECTIONS, prepare_branch_summary
from web_agent.runtime.rollback.candidate_context import build_candidate_context
from web_agent.runtime.rollback.candidate_request import prepare_candidate_request
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.context.preflight import preflight_request
from web_agent.observability.rollback_console import show_rollback_progress


@pytest.fixture
def candidate(tmp_path, request):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    checkpoints = CheckpointStore(events)
    snapshots = ContextSnapshotStore(events.blob_store)
    prefix = [SystemMessage(id="system", content="Review local sample records."),
              HumanMessage(id="task", content="Keep the verified sample count.")]
    context_ref = snapshots.save(messages=prefix)
    first = events.append(thread_id="sample", event_type=EventType.STATE_CHANGE, content={"rows": 10})
    facts = {"old": {"kind": "verified", "summary": "10 rows", "evidence_refs": [first.event_id], "supersedes": []}}
    baseline = checkpoints.save(
        thread_id="sample", checkpoint_key="baseline", state={"tier": 1, "facts": facts},
        next_node=None, context_ref=context_ref, round_snapshot_pending=True,
    )
    snapshot = checkpoints.ensure_round_snapshot(thread_id="sample", checkpoint_event_id=baseline.event_id)
    second = events.append(thread_id="sample", event_type=EventType.STATE_CHANGE, content={"rows": 12})
    unknown = events.append(thread_id="sample", event_type=EventType.STATE_CHANGE, content={"status": "unknown"})
    facts["current"] = {"kind": "verified", "summary": "12 rows", "evidence_refs": [second.event_id], "supersedes": ["old"]}
    current = checkpoints.save(
        thread_id="sample", checkpoint_key="current", state={"facts": facts, "environment": {
            "row_count": {"value": 12, "verified": True, "evidence_refs": [second.event_id]},
            "format": {"value": "table", "verified": True, "evidence_refs": [second.event_id]},
        }}, next_node=None, context_ref=context_ref,
    )
    summary = {key: [] for key in SUMMARY_SECTIONS}
    summary["overview"] = [{"text": "Count updated " * getattr(request, "param", 1), "fact_ids": ["current"], "event_ids": [second.event_id]}]
    summary["hypotheses"] = [{"text": "ARCHIVE_ONLY_HYPOTHESIS", "fact_ids": [], "event_ids": [first.event_id]}]
    summary["environment_changes"] = [{
        "object_id": "sample", "field": "row_count", "summary": "ARCHIVE_ONLY_HISTORY",
        "changes": [
            {"before": {"known": True, "value": 10}, "after": {"known": True, "value": 12},
             "outcome": "changed", "event_ids": [second.event_id]},
            {"before": {"known": True, "value": 12}, "after": {"known": False, "value": None},
             "outcome": "unknown", "event_ids": [unknown.event_id]},
        ],
        "current_state": {"known": False, "value": None, "reason": "missing_result", "event_ids": [unknown.event_id]},
        "last_verified_state": {"known": True, "value": 12, "event_ids": [second.event_id]},
    }]
    saved = prepare_branch_summary(
        events, thread_id="sample", summary_key="fixture", branch_id="branch", start_sequence=1,
        checkpoint_event_id=current.event_id, evaluate=lambda scope: AIMessage(content=json.dumps(summary)),
    )
    assert events.load_content(saved)["status"] == "ready"
    options = dict(thread_id="sample", snapshot_event_id=snapshot.event_id,
                   checkpoint_event_id=current.event_id, summary_event_id=saved.event_id)
    return events, options, prefix, saved


def test_candidate_preserves_prefix_projects_current_data_and_is_read_only(candidate, tmp_path):
    events, options, prefix, saved = candidate
    before = list(events.iter_events("sample"))
    messages = build_candidate_context(events, **options)
    assert messages[:2] == prefix and len(messages) == 3
    assert isinstance(messages[2], HumanMessage)
    body = json.loads(messages[2].content)
    assert [fact["id"] for fact in body["facts"]] == ["current"]
    assert body["environment"]["row_count"]["current_state"]["reason"] == "missing_result"
    assert body["environment"]["row_count"]["last_verified_state"]["value"] == 12
    assert body["environment"]["format"]["current_state"]["value"] == "table"
    assert set(body["handoff"]) == {"overview", "attempts", "open_questions"}
    assert body["summary_ref"] == {"event_id": saved.event_id}
    assert "ARCHIVE_ONLY" not in messages[2].content
    assert "ARCHIVE_ONLY" in json.dumps(events.load_content(saved))
    reopened = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    assert build_candidate_context(reopened, **options) == messages
    messages[0].content = "mutated fixture"
    assert build_candidate_context(reopened, **options)[:2] == prefix
    assert list(events.iter_events("sample")) == before


def serialize_request(messages):
    return {"messages": [
        {"role": "system" if isinstance(message, SystemMessage) else "user", "content": message.content}
        for message in messages
    ]}


def test_prepare_complete_request_checks_extra_fields_and_preserves_state(candidate):
    events, options, _, _ = candidate
    before = list(events.iter_events("sample"))
    ready = prepare_candidate_request(events, **options, input_budget=100000, request_builder=serialize_request)
    assert ready.ok and ready.request and ready.compression_passes == 0
    assert ready.preflight.ok
    budget = ready.preflight.estimated_input

    def with_tools(messages):
        return {**serialize_request(messages), "tools": [{"description": "fixture " * 1000}]}

    failed = prepare_candidate_request(events, **options, input_budget=budget, request_builder=with_tools)
    assert failed.reason == "input_budget_exceeded" and failed.request is None and failed.messages == ()
    assert list(events.iter_events("sample")) == before


@pytest.mark.parametrize("candidate", [400], indirect=True)
@pytest.mark.parametrize("emergency", [False, True])
def test_only_handoff_compression_can_make_request_fit(candidate, emergency, capsys):
    events, options, _, _ = candidate
    original = build_candidate_context(events, **options)
    body = json.loads(original[2].content)
    final_body = deepcopy(body)
    final_body["handoff"]["overview"][0]["text"] = "Count updated"
    small = [*original[:2], original[2].model_copy(update={"content": json.dumps(
        final_body, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )})]
    budget = preflight_request(serialize_request(small), input_budget=100000).estimated_input
    modes = []

    def compress(handoff, mode):
        modes.append(mode)
        handoff["overview"][0]["text"] = "Count updated " * (50 if emergency and mode == "normal" else 1)
        handoff["overview"][0]["text"] = handoff["overview"][0]["text"].strip()
        return AIMessage(content=json.dumps(handoff))

    before = list(events.iter_events("sample"))
    ready = prepare_candidate_request(
        events, **options, input_budget=budget, request_builder=serialize_request, compress_handoff=compress,
        on_progress=show_rollback_progress,
    )
    assert ready.ok
    assert modes == (["normal", "emergency"] if emergency else ["normal"])
    actual = json.loads(ready.messages[2].content)
    for key in ("facts", "environment", "summary_ref"):
        assert actual[key] == body[key]
    assert ready.messages[:2] == tuple(original[:2])
    assert ready.preflight.estimated_input <= budget
    assert list(events.iter_events("sample")) == before
    output = capsys.readouterr().out
    assert "候选预检 · 输入估算" in output
    assert "输入超出预算（input_budget_exceeded）" in output
    assert "交接压缩 · 普通 · 处理中" in output
    assert ("交接压缩 · 紧急 · 处理中" in output) is emergency
    assert "token · 通过" in output


@pytest.mark.parametrize("candidate", [400], indirect=True)
@pytest.mark.parametrize("failure", ["exception", "invalid", "drop_reference", "still_large", "stop"])
def test_compression_failure_leaves_committed_window_available(candidate, failure):
    events, options, _, _ = candidate
    current = CheckpointStore(events).load_latest(thread_id="sample")
    before = list(events.iter_events("sample"))
    modes = []

    def compress(handoff, mode):
        modes.append(mode)
        if failure == "exception":
            raise TimeoutError("synthetic timeout")
        if failure == "stop":
            raise KeyboardInterrupt()
        if failure == "invalid":
            return AIMessage(content="{}")
        handoff["overview"][0]["text"] = "Count updated " * (100 if mode == "normal" else 50)
        if failure == "drop_reference":
            handoff["overview"][0]["fact_ids"] = []
        return AIMessage(content=json.dumps(handoff))

    def run():
        return prepare_candidate_request(
            events, **options, input_budget=1, request_builder=serialize_request, compress_handoff=compress,
        )

    if failure == "stop":
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        failed = run()
        assert not failed.ok and failed.request is None and failed.messages == ()
        assert len(modes) == (2 if failure == "still_large" else 1)
    assert CheckpointStore(events).load_latest(thread_id="sample") == current
    assert list(events.iter_events("sample")) == before


def test_request_builder_cannot_change_protected_candidate_content(candidate):
    events, options, _, _ = candidate

    def changed(messages):
        messages[2].content = "fixture changed by builder"
        return serialize_request(messages)

    failed = prepare_candidate_request(events, **options, input_budget=100000, request_builder=changed)
    assert failed.reason == "request_builder_failed" and failed.request is None


def test_final_request_rejects_an_incomplete_appended_tool_group(candidate):
    events, options, _, _ = candidate

    def incomplete(messages):
        request = serialize_request(messages)
        request["messages"].append({"role": "assistant", "tool_calls": [{"id": "fixture-call"}]})
        return request

    failed = prepare_candidate_request(events, **options, input_budget=100000, request_builder=incomplete)
    assert failed.reason == "incomplete_tool_pairs" and failed.request is None


def test_final_reference_check_catches_evidence_unavailable_after_serialization(candidate, monkeypatch):
    events, options, _, _ = candidate
    original_load = events.load_content

    def builder(messages):
        reference = json.loads(messages[2].content)["facts"][0]["evidence_refs"][0]

        def unavailable(event):
            if event.event_id == reference:
                raise FileNotFoundError("synthetic unavailable evidence")
            return original_load(event)

        monkeypatch.setattr(events, "load_content", unavailable)
        return serialize_request(messages)

    failed = prepare_candidate_request(events, **options, input_budget=100000, request_builder=builder)
    assert failed.reason == "unreadable_reference" and failed.request is None


@pytest.mark.parametrize("case", ["foreign", "mismatched_summary", "newer_snapshot", "missing_source"])
def test_invalid_sources_leave_current_checkpoint_unchanged(candidate, case):
    events, options, _, _ = candidate
    options = dict(options)
    original = CheckpointStore(events).load_latest(thread_id="sample")
    if case == "foreign":
        options["thread_id"] = "other"
    elif case == "missing_source":
        options["summary_event_id"] = "missing"
    elif case == "newer_snapshot":
        snapshot = events.load_content(events.get_event(options["snapshot_event_id"]))
        options["checkpoint_event_id"] = snapshot["checkpoint_event_id"]
    else:
        current = events.load_content(events.get_event(options["checkpoint_event_id"]))
        different = CheckpointStore(events).save(
            thread_id="sample", checkpoint_key="different", state=current["state"], next_node=None,
            context_ref=current["context_ref"],
        )
        options["checkpoint_event_id"] = different.event_id
        original = CheckpointStore(events).load_latest(thread_id="sample")
    before = list(events.iter_events("sample"))
    with pytest.raises(ValueError):
        build_candidate_context(events, **options)
    assert CheckpointStore(events).load_latest(thread_id="sample") == original
    assert list(events.iter_events("sample")) == before
