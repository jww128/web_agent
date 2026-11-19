import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from web_agent.branch_summary import SUMMARY_SECTIONS, prepare_branch_summary
from web_agent.candidate_context import build_candidate_context
from web_agent.checkpoint import CheckpointStore
from web_agent.context_snapshot import ContextSnapshotStore
from web_agent.event_store import BlobStore, EventStore, EventType


@pytest.fixture
def candidate(tmp_path):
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
    summary["overview"] = [{"text": "Count updated", "fact_ids": ["current"], "event_ids": [second.event_id]}]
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
