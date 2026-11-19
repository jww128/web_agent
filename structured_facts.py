"""Build verified facts from registered fields in committed result records."""

import hashlib
import json
from collections.abc import Mapping

from langchain_core.messages import ToolMessage

from web_agent._history_archive import _HistoryArchiveStore, _HistoryReference
from web_agent.event_store import EventRecord, EventStore, EventType
from web_agent.state import Fact


def _committed_event(event: EventRecord | None, checkpoint: EventRecord, kind: EventType) -> EventRecord:
    if (
        event is None
        or event.thread_id != checkpoint.thread_id
        or event.event_type != kind
        or event.sequence > checkpoint.sequence
    ):
        raise ValueError("evidence is outside the checkpoint's committed records")
    return event


def _source_checkpoint(events: EventStore, thread_id: str, checkpoint_event_id: str) -> EventRecord:
    checkpoint = events.get_event(checkpoint_event_id)
    if checkpoint is None or checkpoint.thread_id != thread_id or checkpoint.event_type != EventType.CHECKPOINT:
        raise ValueError("invalid source checkpoint")
    return checkpoint


def extract_verified_facts(
    events: EventStore,
    *,
    thread_id: str,
    checkpoint_event_id: str,
    evidence: str | _HistoryReference,
    registered_fields: Mapping[str, tuple[str, ...]],
) -> dict[str, Fact]:
    """Return a State.facts update for one committed structured result."""
    checkpoint = _source_checkpoint(events, thread_id, checkpoint_event_id)

    archived = None
    if isinstance(evidence, _HistoryReference):
        _committed_event(events.get_event(evidence.archive_event_id), checkpoint, EventType.MESSAGE_ARCHIVE)
        archived = _HistoryArchiveStore(events).read(thread_id=thread_id, **evidence.to_dict()).message
        if not isinstance(archived, ToolMessage):
            raise ValueError("archived evidence is not a tool result")
        event = _committed_event(
            events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"tool-result:{archived.tool_call_id}"),
            checkpoint,
            EventType.TOOL_RESULT,
        )
        if event.metadata.get("message_id") != archived.id or event.metadata.get("tool_name") != archived.name:
            raise ValueError("archive does not match the original tool result")
    else:
        event = _committed_event(events.get_event(evidence), checkpoint, EventType.TOOL_RESULT)
    return _extract_result_fields(events, event, registered_fields, archived)


def collect_committed_facts(
    events: EventStore,
    *,
    thread_id: str,
    checkpoint_event_id: str,
    after_sequence: int,
    registered_fields: Mapping[str, tuple[str, ...]],
) -> dict[str, Fact]:
    """Read original result events in the newly committed sequence range."""
    checkpoint = _source_checkpoint(events, thread_id, checkpoint_event_id)
    facts: dict[str, Fact] = {}
    for event in events.iter_events(thread_id, start_sequence=after_sequence + 1, end_sequence=checkpoint.sequence):
        if event.event_type == EventType.TOOL_RESULT:
            facts.update(_extract_result_fields(events, event, registered_fields))
    return facts


def _extract_result_fields(
    events: EventStore,
    event: EventRecord,
    registered_fields: Mapping[str, tuple[str, ...]],
    archived: ToolMessage | None = None,
) -> dict[str, Fact]:
    tool_name = event.metadata.get("tool_name")
    fields = registered_fields.get(tool_name, ()) if isinstance(tool_name, str) else ()
    if event.metadata.get("status") != "success" or not fields:
        return {}

    result = events.load_content(event)
    if archived is not None and archived.content != result:
        raise ValueError("archive content does not match the original tool result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            return {}
    if not isinstance(result, dict) or result.get("tool") != tool_name or result.get("ok") is not True:
        return {}
    data = result.get("data")
    if not isinstance(data, dict):
        return {}

    facts: dict[str, Fact] = {}
    for field in fields:
        value = data.get(field)
        if type(value) not in (str, int, float, bool):
            continue
        try:
            encoded_value = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except ValueError:
            continue
        identity = json.dumps([event.event_id, field], ensure_ascii=False, separators=(",", ":"))
        fact_id = "fact:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
        facts[fact_id] = {
            "id": fact_id,
            "kind": "verified",
            "summary": f"{field} = {encoded_value}",
            "source": "tool",
            "evidence_refs": [event.event_id],
            "confidence": 1.0,
            "stage": "fact_intake",
            "created_at": event.created_at,
            "supersedes": [],
        }
    return facts
