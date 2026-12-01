import json
import pytest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.snapshots.progress import latest_recoverable_snapshot
from web_agent.runtime.rollback.runtime import _cached_compressor, fact_field_registry, settle_round
from web_agent.runtime.snapshots.review import record_snapshot_review, set_snapshot_review_grade
from web_agent.observability.rollback_console import show_rollback_progress


def test_review_baseline_uses_eligible_snapshot_and_records_empty_fact_change(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    checkpoints = CheckpointStore(events)
    context = ContextSnapshotStore(events.blob_store).save(messages=[
        SystemMessage(id="sys", content="Local records"), HumanMessage(id="task", content="Review count"),
    ])
    evidence = events.append(thread_id="sample", event_type=EventType.STATE_CHANGE, content={"count": 12})
    snapshots = []
    requests = []
    for index, ids in enumerate((["a"], ["a", "b"], ["a", "b", "c"], []), start=1):
        facts = {key: {"kind": "verified", "summary": key, "evidence_refs": [evidence.event_id], "supersedes": []} for key in ids}
        checkpoint = checkpoints.save(thread_id="sample", checkpoint_key=str(index), state={"tier": index, "facts": facts},
                                      next_node=None, context_ref=context, round_snapshot_pending=True)
        snapshot = checkpoints.ensure_round_snapshot(thread_id="sample", checkpoint_event_id=checkpoint.event_id)
        snapshots.append(snapshot)

        def evaluate(payload):
            requests.append(payload)
            progress = index == 1
            return AIMessage(content=json.dumps({"progress": progress, "fact_ids": ids if progress else [], "reason": "Local record review"}))

        record_snapshot_review(events, snapshot, facts, evaluate)
    assert requests[1]["added_fact_ids"] == ["b"]
    assert requests[2]["added_fact_ids"] == ["b", "c"]
    assert requests[3]["removed_fact_ids"] == ["a"]
    assert latest_recoverable_snapshot(events, "sample", before_sequence=10000) == snapshots[0]
    set_snapshot_review_grade(events, "sample", 2, "progress")
    assert latest_recoverable_snapshot(events, "sample", before_sequence=10000) == snapshots[1]
    set_snapshot_review_grade(events, "sample", 2, "ordinary")
    assert latest_recoverable_snapshot(events, "sample", before_sequence=10000) == snapshots[0]


def test_stall_settlement_is_idempotent_and_unobserved_round_breaks_baseline(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    state = {}
    checkpoint = type("Checkpoint", (), {"event_id": "source"})()
    for round_number, status, ids in ((1, "scanned", ["a"]), (2, "scanned", ["a"]),
                                      (3, "disabled", ["a"]), (4, "scanned", ["a"]),
                                      (5, "scanned", ["a"]), (6, "scanned", ["a", "b"])):
        snapshot = events.append(thread_id="sample", event_type=EventType.ROUND_SNAPSHOT, content={
            "round": round_number, "fact_scan_status": status, "fact_ids": ids,
        })
        update = settle_round(events, state, checkpoint, snapshot, can_continue=False)
        state.update(update)
        assert settle_round(events, state, checkpoint, snapshot, can_continue=False) == update
        assert state["stall_count"] == (1 if round_number in (2, 5) else 0)


def test_fact_registry_validates_configured_field_contract():
    assert fact_field_registry('{"fixture_import":["rows"]}') == {"fixture_import": ("rows",)}
    assert fact_field_registry("") == {}


def test_compression_cache_reopens_and_does_not_replay_unknown_call(tmp_path, capsys):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    calls = []

    def evaluate(handoff, mode):
        calls.append(mode)
        if mode == "emergency":
            raise KeyboardInterrupt()
        return AIMessage(content='{"overview":[]}', additional_kwargs={"reasoning_content": "synthetic-private-field"})

    first = _cached_compressor(events, "sample", "fixture", evaluate)({}, "normal")
    reopened = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    cached = _cached_compressor(reopened, "sample", "fixture", evaluate, show_rollback_progress)
    assert cached({}, "normal").content == first.content
    assert calls == ["normal"]
    with pytest.raises(KeyboardInterrupt):
        cached({}, "emergency")
    with pytest.raises(RuntimeError, match="unknown"):
        cached({}, "emergency")
    assert calls == ["normal", "emergency"]
    assert "synthetic-private-field" not in "".join(json.dumps(reopened.load_content(event)) for event in reopened.iter_events("sample"))
    output = capsys.readouterr().out
    assert "交接压缩 · 普通 · 复用已保存结果" in output
    assert "交接压缩 · 紧急 · 上次调用结果未知" in output


def test_compression_cache_rejects_block_payload_before_archiving(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))

    def evaluate(handoff, mode):
        return AIMessage(content=[{"type": "reasoning", "reasoning": "synthetic-block-value"}])

    with pytest.raises(ValueError, match="invalid compression"):
        _cached_compressor(events, "sample", "fixture", evaluate)({}, "normal")
    stored = "".join(json.dumps(events.load_content(event)) for event in events.iter_events("sample"))
    assert "synthetic-block-value" not in stored
