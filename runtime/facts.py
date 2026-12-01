"""Build verified facts from registered fields in committed result records."""

import hashlib
import json
from collections.abc import Mapping

from langchain_core.messages import ToolMessage

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference
from web_agent.storage.checkpoint import _source_checkpoint
from web_agent.storage.events import EventRecord, EventStore, EventType
from web_agent.domain.fact_fields import DEFAULT_FACT_FIELDS
from web_agent.domain.state import Fact


def _committed_event(event: EventRecord | None, checkpoint: EventRecord, kind: EventType) -> EventRecord:
    if (
        event is None
        or event.thread_id != checkpoint.thread_id
        or event.event_type != kind
        or event.sequence > checkpoint.sequence
    ):
        raise ValueError("evidence is outside the checkpoint's committed records")
    return event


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
    calls = {
        call.metadata.get("tool_call_id"): call
        for call in events.iter_events(thread_id, end_sequence=event.sequence - 1)
        if call.event_type == EventType.TOOL_CALL
    }
    return _extract_result_fields(events, event, registered_fields, archived,
                                  call=calls.get(event.metadata.get("tool_call_id")))


def collect_committed_facts(
    events: EventStore,
    *,
    thread_id: str,
    checkpoint_event_id: str,
    after_sequence: int,
    registered_fields: Mapping[str, tuple[str, ...]],
    diagnostics: dict[str, int] | None = None,
) -> dict[str, Fact]:
    """Admit new observations, preserving immutable facts and repeat evidence."""
    checkpoint = _source_checkpoint(events, thread_id, checkpoint_event_id)
    stats = diagnostics if diagnostics is not None else {}
    stats.update(dict.fromkeys(("scanned", "admitted", "duplicate", "unregistered", "failed",
                               "invalid_result", "missing_scope", "missing_fields", "invalid_fields"), 0))
    previous = events.load_content(checkpoint).get("state", {}).get("facts", {})
    superseded = {key for fact in previous.values() for key in fact.get("supersedes", [])}
    active = {fact["observation_key"]: fact for key, fact in previous.items()
              if key not in superseded and fact.get("kind") == "verified" and fact.get("observation_key")
              and isinstance(fact.get("observation_value_hash"), str)}
    facts: dict[str, Fact] = {}
    calls = {}
    for event in events.iter_events(thread_id, start_sequence=after_sequence + 1, end_sequence=checkpoint.sequence):
        if event.event_type == EventType.TOOL_CALL:
            calls[event.metadata.get("tool_call_id")] = event
        if event.event_type == EventType.TOOL_RESULT:
            stats["scanned"] += 1
            call_id = event.metadata.get("tool_call_id")
            if (call_id not in calls and registered_fields.get(event.metadata.get("tool_name"))
                    and event.metadata.get("status") == "success"):
                # A supplied scan cursor may start after the matching call.
                for prior in events.iter_events(thread_id, end_sequence=after_sequence):
                    if prior.event_type == EventType.TOOL_CALL and prior.metadata.get("tool_call_id") == call_id:
                        calls[call_id] = prior
            extracted = _extract_result_fields(events, event, registered_fields,
                                               call=calls.get(call_id), stats=stats)
            for fact in extracted.values():
                key = fact.get("observation_key")
                old = active.get(key)
                if fact["id"] in previous:
                    # Old checkpoints may contain the same immutable Fact without
                    # the new observation metadata. Never rewrite that record.
                    admitted = previous[fact["id"]]
                    stats["duplicate"] += 1
                    if key and fact["id"] not in superseded:
                        active[key] = {**fact, **admitted}
                elif old and old["observation_value_hash"] == fact["observation_value_hash"]:
                    stats["duplicate"] += 1
                    admitted = old
                else:
                    if old:
                        fact["supersedes"] = [old["id"]]
                    facts[fact["id"]] = admitted = fact
                    stats["admitted"] += 1
                    if key:
                        active[key] = fact
                # A separate link preserves repeat evidence without modifying a Fact.
                events.append(
                    thread_id=thread_id, event_type=EventType.FACT_EVIDENCE,
                    dedupe_key=f"fact-evidence:{event.event_id}:{admitted['id']}",
                    content={"fact_id": admitted["id"], "evidence_ref": event.event_id},
                )
    return facts


def _extract_result_fields(
    events: EventStore,
    event: EventRecord,
    registered_fields: Mapping[str, tuple[str, ...]],
    archived: ToolMessage | None = None,
    *,
    call: EventRecord | None = None,
    stats: dict[str, int] | None = None,
) -> dict[str, Fact]:
    def skip(reason):
        if stats is not None:
            stats[reason] += 1
        return {}

    tool_name = event.metadata.get("tool_name")
    fields = registered_fields.get(tool_name, ()) if isinstance(tool_name, str) else ()
    if not fields:
        return skip("unregistered")
    if event.metadata.get("status") != "success":
        return skip("failed")

    result = events.load_content(event)
    if archived is not None and archived.content != result:
        raise ValueError("archive content does not match the original tool result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            return skip("invalid_result")
    if not isinstance(result, dict) or result.get("tool") != tool_name:
        return skip("invalid_result")
    if result.get("ok") is not True:
        return skip("failed")
    data = result.get("data")
    if not isinstance(data, dict):
        return skip("invalid_result")

    scope = None
    if call is not None:
        request = events.load_content(call)
        if isinstance(request, dict) and request.get("name") == tool_name and isinstance(request.get("args"), dict):
            scope = [tool_name, request["args"]]
    if tool_name in DEFAULT_FACT_FIELDS:
        # The returned URL identifies the observed resource, including redirects.
        if scope is None or not isinstance(data.get("url"), str) or not data["url"].strip():
            return skip("missing_scope")
        scope.append(data["url"])
        if tool_name == "source_reader":
            scope.extend(data.get(key) for key in ("start_line", "start_offset", "end_line"))

    facts: dict[str, Fact] = {}
    for field in fields:
        value = data.get(field)
        if field not in data:
            if stats is not None:
                stats["missing_fields"] += 1
            continue
        if type(value) not in (str, int, float, bool):
            if stats is not None:
                stats["invalid_fields"] += 1
            continue
        try:
            encoded_value = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except ValueError:
            if stats is not None:
                stats["invalid_fields"] += 1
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
        if scope is not None:
            try:
                observation = json.dumps([scope, field], ensure_ascii=False, sort_keys=True,
                                         allow_nan=False, separators=(",", ":"))
            except (ValueError, TypeError, RecursionError):
                return skip("invalid_result")
            facts[fact_id].update(
                observation_key=hashlib.sha256(observation.encode("utf-8")).hexdigest(),
                observation_value_hash=hashlib.sha256(encoded_value.encode("utf-8")).hexdigest(),
            )
    return facts
