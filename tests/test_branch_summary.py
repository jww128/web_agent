import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage

from web_agent.runtime.rollback.summary import SUMMARY_SECTIONS, prepare_branch_summary
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.events import BlobStore, EventStore, EventType


@pytest.fixture
def records(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    evidence = events.append(thread_id="sample", event_type=EventType.STATE_CHANGE, content={"rows": 12})
    checkpoint = CheckpointStore(events).save(
        thread_id="sample", checkpoint_key="source", next_node=None,
        state={"environment": {"row_count": {
            "verified": True, "value": 12, "evidence_refs": [evidence.event_id],
        }}, "facts": {
            "old-count": {"kind": "verified", "supersedes": []},
            "count": {"kind": "verified", "supersedes": ["old-count"]},
        }},
    )
    return events, evidence, checkpoint


def result(evidence):
    summary = {section: [] for section in SUMMARY_SECTIONS}
    summary["overview"] = [{"text": "Sample contains 12 rows", "fact_ids": ["count"], "event_ids": [evidence.event_id]}]
    confirmed = {"known": True, "value": 12, "event_ids": [evidence.event_id]}
    summary["environment_changes"] = [{
        "object_id": "sample", "field": "row_count", "summary": "Sample count confirmed.",
        "changes": [{
            "before": {"known": False, "value": None}, "after": {"known": True, "value": 12},
            "outcome": "changed", "event_ids": [evidence.event_id],
        }],
        "current_state": {**confirmed, "reason": "confirmed"}, "last_verified_state": confirmed,
    }]
    return summary


def prepare(events, checkpoint, evaluate, **overrides):
    return prepare_branch_summary(events, **{
        "thread_id": "sample", "summary_key": "summary-1", "branch_id": "branch-1",
        "checkpoint_event_id": checkpoint.event_id, "start_sequence": 1,
        "evaluate": evaluate, **overrides,
    })


def test_saved_summary_is_reused_after_reopening_without_calling_model(records, tmp_path):
    events, evidence, checkpoint = records
    source = events.load_content(checkpoint)
    expected = result(evidence)
    calls = []

    def evaluate(scope):
        calls.append(deepcopy(scope))
        assert scope["end_sequence"] == checkpoint.sequence
        assert scope["fact_ids"] == ["count"]
        scope["fact_ids"].clear()
        return AIMessage(content=json.dumps(expected), additional_kwargs={"reasoning_content": "synthetic-placeholder"})

    saved = prepare(events, checkpoint, evaluate)
    assert events.load_content(saved)["summary"] == expected
    assert len(calls) == 1
    reopened = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))

    def forbidden(scope):
        pytest.fail("saved summary called the model")

    assert prepare(reopened, checkpoint, forbidden) == saved
    assert reopened.load_content(checkpoint) == source
    stored = "".join(json.dumps(reopened.load_content(event)) for event in reopened.iter_events("sample"))
    assert "synthetic-placeholder" not in stored
    with pytest.raises(ValueError, match="collision"):
        prepare(reopened, checkpoint, forbidden, branch_id="different-branch")


@pytest.mark.parametrize("failure", ["timeout", "truncated", "invalid", "reference"])
def test_two_failed_attempts_are_durable(records, tmp_path, failure):
    events, evidence, checkpoint = records
    calls = []
    summary = result(evidence)
    if failure == "reference":
        summary["overview"][0]["event_ids"] = ["missing"]

    def evaluate(scope):
        calls.append(scope["attempt"])
        if failure == "timeout":
            raise TimeoutError("synthetic private error")
        if failure == "invalid":
            return AIMessage(content="{}")
        return AIMessage(content=json.dumps(summary), response_metadata={"finish_reason": "length" if failure == "truncated" else "stop"})

    saved = prepare(events, checkpoint, evaluate)
    assert calls == [1, 2]
    reason = {"timeout": "summary_timeout", "truncated": "summary_truncated", "invalid": "invalid_summary", "reference": "invalid_reference"}[failure]
    assert events.load_content(saved)["reason"] == reason
    reopened = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    assert prepare(reopened, checkpoint, evaluate) == saved
    assert calls == [1, 2]


def test_retry_succeeds_after_first_interruption(records, tmp_path):
    events, evidence, checkpoint = records

    def interrupted(scope):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        prepare(events, checkpoint, interrupted)
    reopened = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    calls = []

    def evaluate(scope):
        calls.append(scope["attempt"])
        return AIMessage(content=json.dumps(result(evidence)))

    saved = prepare(reopened, checkpoint, evaluate)
    assert calls == [2] and reopened.load_content(saved)["status"] == "ready"
    failures = [reopened.load_content(event) for event in reopened.iter_events("sample") if event.event_type == EventType.BRANCH_SUMMARY_FINISHED]
    assert failures[0]["reason"] == "interrupted_attempt"


@pytest.mark.parametrize("boundary", ["late", "foreign", "early", "superseded"])
def test_summary_rejects_references_outside_fixed_scope(records, boundary):
    events, evidence, checkpoint = records
    summary = result(evidence)
    options = {}
    if boundary == "superseded":
        summary["overview"][0]["fact_ids"] = ["old-count"]
    elif boundary == "early":
        options["start_sequence"] = checkpoint.sequence
    else:
        extra = events.append(thread_id="other" if boundary == "foreign" else "sample", event_type=EventType.STATE_CHANGE, content={"rows": 20})
        summary["overview"][0]["event_ids"] = [extra.event_id]
    saved = prepare(events, checkpoint, lambda scope: AIMessage(content=json.dumps(summary)), **options)
    assert events.load_content(saved)["reason"] == "invalid_reference"


def test_timeout_then_valid_reply_saves_second_attempt(records):
    events, evidence, checkpoint = records
    calls = []

    def evaluate(scope):
        calls.append(scope["attempt"])
        if scope["attempt"] == 1:
            raise TimeoutError("synthetic private error")
        return AIMessage(content=json.dumps(result(evidence)))

    saved = prepare(events, checkpoint, evaluate)
    assert calls == [1, 2]
    assert events.load_content(saved)["status"] == "ready"
    assert events.load_content(saved)["attempt"] == 2


@pytest.mark.parametrize("already_saved", [False, True])
def test_legacy_summary_scope_preserves_original_format(records, already_saved):
    events, evidence, checkpoint = records
    scope = {
        "schema_version": 1, "branch_id": "branch-1", "checkpoint_event_id": checkpoint.event_id,
        "start_sequence": 1, "end_sequence": checkpoint.sequence, "fact_ids": ["count"],
    }
    scope_event = events.append(
        thread_id="sample", event_type=EventType.BRANCH_SUMMARY_SCOPE,
        dedupe_key="branch-summary:summary-1:scope", content=scope,
    )
    legacy_summary = result(evidence)
    legacy_summary["environment_changes"] = [{
        "text": "Sample count is 12.", "fact_ids": ["count"], "event_ids": [evidence.event_id],
    }]
    if already_saved:
        events.append(
            thread_id="sample", event_type=EventType.BRANCH_SUMMARY_FINISHED,
            dedupe_key="branch-summary:summary-1:attempt:1:finished",
            content={"scope_id": scope_event.event_id, "attempt": 1, "status": "ready", "summary": legacy_summary},
        )

    def evaluate(descriptor):
        assert not already_saved
        assert "summary_schema_version" not in descriptor
        return AIMessage(content=json.dumps(legacy_summary))

    saved = prepare(events, checkpoint, evaluate)
    assert events.load_content(saved)["summary"] == legacy_summary


def test_environment_conflict_is_archived_without_overwriting_checkpoint(records):
    events, evidence, checkpoint = records
    original = events.load_content(checkpoint)
    summary = result(evidence)
    item = summary["environment_changes"][0]
    item["changes"][0]["after"]["value"] = 13
    item["current_state"]["value"] = 13
    item["last_verified_state"]["value"] = 13
    saved = prepare(events, checkpoint, lambda scope: AIMessage(content=json.dumps(summary)))
    assert events.load_content(saved)["status"] == "ready"
    normalized = events.load_content(saved)["summary"]["environment_changes"][0]
    assert normalized["current_state"]["reason"] == "conflicting_evidence"
    assert normalized["last_verified_state"]["value"] == 12
    assert normalized["changes"][0]["after"]["value"] == 13
    assert events.load_content(checkpoint) == original
