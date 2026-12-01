import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.runtime.state_projector import StateProjector
from web_agent.runtime.facts import collect_committed_facts, extract_verified_facts


THREAD = "import-fixture"
FIELDS = {"sample_import": ("rows_imported",)}


@pytest.fixture
def records(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    return events, EventRecorder(events), CheckpointStore(events)


def record_result(recorder, *, status="success", data=None, label="fixture"):
    reply = ToolMessage(
        id=f"{label}-result", name="sample_import", tool_call_id=f"{label}-call", status=status,
        content=json.dumps({
            "ok": status == "success",
            "tool": "sample_import",
            "data": {"rows_imported": 120, "diagnostic": "unregistered"} if data is None else data,
        }),
    )
    event, *_ = recorder.record_message(thread_id=THREAD, message=reply)
    return event, reply


def archive_result(events, result):
    archive = _HistoryArchiveStore(events).archive(
        thread_id=THREAD, archive_key="fixture-archive", keep_recent=0,
        messages=[
            SystemMessage(id="fixture-system", content="Summarize local records"),
            HumanMessage(id="fixture-task", content="Check a sample import"),
            AIMessage(id="fixture-reply", content="", tool_calls=[
                {"name": "sample_import", "args": {}, "id": "fixture-call"},
            ]),
            result,
        ],
    )
    return _HistoryReference(archive.event_id, result.id)


def extract(events, checkpoint, evidence, *, thread=THREAD):
    return extract_verified_facts(
        events, thread_id=thread, checkpoint_event_id=checkpoint.event_id,
        evidence=evidence, registered_fields=FIELDS,
    )


def test_first_admission_after_archiving_is_identical_to_direct_admission(records):
    events, recorder, checkpoints = records
    event, reply = record_result(recorder)
    reference = archive_result(events, reply)
    checkpoint = checkpoints.save(thread_id=THREAD, checkpoint_key="fixture", state={}, next_node=None)
    facts = extract(events, checkpoint, reference)

    assert facts == extract(events, checkpoint, event.event_id)
    assert len(facts) == 1
    fact = next(iter(facts.values()))
    assert fact["kind"] == "verified"
    assert fact["summary"] == "rows_imported = 120"
    assert fact["evidence_refs"] == [event.event_id]


def test_committed_fact_survives_later_archiving_and_duplicate_admission(records):
    events, recorder, checkpoints = records
    event, reply = record_result(recorder)
    before = checkpoints.save(thread_id=THREAD, checkpoint_key="before", state={}, next_node=None)
    facts = extract(events, before, event.event_id)
    reference = archive_result(events, reply)
    after = checkpoints.save(
        thread_id=THREAD, checkpoint_key="after", state={"facts": facts}, next_node=None,
    )
    saved = checkpoints.load_latest(thread_id=THREAD)
    assert saved.state["facts"] == facts
    repeated = extract(events, after, reference)
    projected = StateProjector().apply(state_before=saved.state, update={"facts": repeated})
    assert projected["facts"] == facts


def test_rejects_results_later_than_source_checkpoint(records):
    events, recorder, checkpoints = records
    checkpoint = checkpoints.save(thread_id=THREAD, checkpoint_key="before", state={}, next_node=None)
    event, _ = record_result(recorder)
    with pytest.raises(ValueError, match="outside the checkpoint"):
        extract(events, checkpoint, event.event_id)


def test_collects_only_new_results_through_source_checkpoint(records):
    events, recorder, checkpoints = records
    record_result(recorder, label="previous")
    previous = checkpoints.save(thread_id=THREAD, checkpoint_key="previous", state={}, next_node=None)
    current, reply = record_result(recorder)
    reference = archive_result(events, reply)
    record_result(recorder, status="error", label="failed")
    checkpoint = checkpoints.save(thread_id=THREAD, checkpoint_key="current", state={}, next_node=None)
    record_result(recorder, label="pending")

    facts = collect_committed_facts(
        events, thread_id=THREAD, checkpoint_event_id=checkpoint.event_id,
        after_sequence=previous.sequence, registered_fields=FIELDS,
    )

    assert len(facts) == 1
    assert facts == extract(events, checkpoint, current.event_id) == extract(events, checkpoint, reference)


def test_rejects_foreign_evidence(records):
    events, recorder, checkpoints = records
    event, _ = record_result(recorder)
    other = "other-fixture"
    checkpoint = checkpoints.save(thread_id=other, checkpoint_key="fixture", state={}, next_node=None)
    with pytest.raises(ValueError, match="outside the checkpoint"):
        extract(events, checkpoint, event.event_id, thread=other)


def test_rejects_archive_with_a_different_result_version(records):
    events, recorder, checkpoints = records
    _, reply = record_result(recorder)
    changed = reply.model_copy(update={"content": reply.content.replace("120", "240")})
    reference = archive_result(events, changed)
    checkpoint = checkpoints.save(thread_id=THREAD, checkpoint_key="fixture", state={}, next_node=None)
    with pytest.raises(ValueError, match="archive content does not match"):
        extract(events, checkpoint, reference)


@pytest.mark.parametrize(("status", "data"), [
    ("error", None),
    ("success", {"diagnostic": "unregistered"}),
    ("success", {"rows_imported": None}),
])
def test_failure_unregistered_and_unknown_values_do_not_create_facts(records, status, data):
    events, recorder, checkpoints = records
    event, _ = record_result(recorder, status=status, data=data)
    checkpoint = checkpoints.save(thread_id=THREAD, checkpoint_key="fixture", state={}, next_node=None)
    assert extract(events, checkpoint, event.event_id) == {}
