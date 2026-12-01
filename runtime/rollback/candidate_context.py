"""Build a candidate message window from committed records."""

import hashlib
import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from web_agent.runtime.rollback.summary import _validate_summary
from web_agent.storage.checkpoint import _source_checkpoint
from web_agent.shared.message_groups import _plan_message_partition
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import EventRecord, EventStore, EventType
from web_agent.domain.state import merge_immutable_records
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _reference


def _record(events: EventStore, thread_id: str, event_id: str, kind: EventType) -> EventRecord:
    event = events.get_event(event_id)
    if event is None or event.thread_id != thread_id or event.event_type != kind:
        raise ValueError("invalid candidate source record")
    return event


def _effective_facts(facts):
    verified = {key: value for key, value in facts.items() if value["kind"] == "verified"}
    superseded = {key for fact in verified.values() for key in fact.get("supersedes", [])}
    return {key: verified[key] for key in sorted(verified.keys() - superseded)}


def _check_references(events, thread_id, references, end_sequence):
    if (
        not isinstance(references, list) or not references
        or any(not isinstance(ref, str) or not ref for ref in references)
    ):
        raise ValueError("invalid candidate evidence references")
    for reference in references:
        event = events.get_event(reference)
        if event is None or event.thread_id != thread_id or event.sequence > end_sequence:
            raise ValueError("candidate evidence is outside the committed range")
        events.load_content(event)


def build_candidate_context(
    events: EventStore,
    *,
    thread_id: str,
    snapshot_event_id: str,
    checkpoint_event_id: str,
    summary_event_id: str,
    summary_history_ref: dict[str, str] | None = None,
    closed_branches: list[dict] | None = None,
) -> list[BaseMessage]:
    """Return an isolated candidate without writing events or changing active state."""
    checkpoint = _source_checkpoint(events, thread_id, checkpoint_event_id)
    source = events.load_content(checkpoint)
    state = source["state"]
    snapshot = _record(events, thread_id, snapshot_event_id, EventType.ROUND_SNAPSHOT)
    if snapshot.sequence > checkpoint.sequence:
        raise ValueError("candidate snapshot is newer than the source checkpoint")
    baseline = events.load_content(snapshot)
    baseline_checkpoint = _source_checkpoint(events, thread_id, baseline["checkpoint_event_id"])
    if baseline_checkpoint.sequence >= snapshot.sequence:
        raise ValueError("invalid snapshot checkpoint order")
    baseline_state = events.load_content(baseline_checkpoint)["state"]
    baseline_facts = _effective_facts(baseline_state.get("facts", {}))
    if baseline["fact_ids"] != list(baseline_facts):
        raise ValueError("snapshot facts do not match their source checkpoint")
    merged = merge_immutable_records(baseline_state.get("facts", {}), state.get("facts", {}))
    facts = _effective_facts(merged)
    projected_facts = []
    for fact_id, fact in facts.items():
        if not isinstance(fact["summary"], str) or not fact["summary"].strip():
            raise ValueError("candidate fact has no summary")
        _check_references(events, thread_id, fact["evidence_refs"], checkpoint.sequence)
        projected_facts.append({
            "id": fact_id, "summary": fact["summary"], "evidence_refs": fact["evidence_refs"],
        })

    summary_event = _record(events, thread_id, summary_event_id, EventType.BRANCH_SUMMARY_FINISHED)
    saved_summary = events.load_content(summary_event)
    if saved_summary["status"] != "ready":
        raise ValueError("candidate requires a successful saved summary")
    scope_event = _record(events, thread_id, saved_summary["scope_id"], EventType.BRANCH_SUMMARY_SCOPE)
    scope = events.load_content(scope_event)
    if (
        scope["checkpoint_event_id"] != checkpoint.event_id
        or scope["end_sequence"] != checkpoint.sequence
        or not checkpoint.sequence < scope_event.sequence < summary_event.sequence
    ):
        raise ValueError("summary is bound to a different source checkpoint")
    environment = state.get("environment", {})
    summary = _validate_summary(
        AIMessage(content=json.dumps(saved_summary["summary"], allow_nan=False)),
        events, thread_id, scope, environment,
    )
    projected_environment = {}
    for field, registered in sorted(environment.items()):
        known = registered.get("verified") is True
        references = registered.get("evidence_refs", [])
        if references:
            _check_references(events, thread_id, references, checkpoint.sequence)
        elif known:
            raise ValueError("verified environment has no evidence")
        last = {"known": known, "value": registered.get("value") if known else None, "event_ids": references}
        projected_environment[field] = {
            "current_state": {**last, "reason": "confirmed" if known else "insufficient_evidence"},
            "last_verified_state": last if known else {"known": False, "value": None, "event_ids": []},
        }
    if scope.get("summary_schema_version", 1) >= 2:
        for item in summary["environment_changes"]:
            projected_environment[item["field"]] = {
                "object_id": item["object_id"], "current_state": item["current_state"],
                "last_verified_state": item["last_verified_state"],
            }
    body = {
        "facts": projected_facts,
        "environment": projected_environment,
        "handoff": {key: summary[key] for key in ("overview", "attempts", "open_questions")},
        "summary_ref": {"event_id": summary_event.event_id},
    }
    if summary_history_ref is not None:
        archived = _HistoryArchiveStore(events).read_available(
            thread_id=thread_id, reference=_reference(summary_history_ref),
        )
        if archived.message is None or json.loads(archived.message.content) != saved_summary["summary"]:
            raise ValueError("summary archive does not match its source")
        body["summary_ref"] = dict(summary_history_ref)
    if closed_branches:
        seen_branches = set()
        for branch in closed_branches:
            if (
                not isinstance(branch, dict)
                or set(branch) != {"branch_id", "continue_allowed", "direction", "summary_ref"}
                or not isinstance(branch["branch_id"], str) or not branch["branch_id"]
                or branch["branch_id"] in seen_branches or branch["continue_allowed"] is not False
                or not isinstance(branch["direction"], list) or not branch["direction"]
                or any(not isinstance(text, str) or not text.strip() for text in branch["direction"])
            ):
                raise ValueError("invalid closed branch record")
            seen_branches.add(branch["branch_id"])
            recorded = _HistoryArchiveStore(events).read_available(
                thread_id=thread_id, reference=_reference(branch["summary_ref"]),
            )
            if recorded.message is None:
                raise ValueError("closed branch summary is unavailable")
        body["closed_branches"] = closed_branches
    serialized = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    snapshots = ContextSnapshotStore(events.blob_store)
    prefix = snapshots.load(content_ref=source["context_ref"])[:2]
    original_prefix = snapshots.load(content_ref=events.load_content(baseline_checkpoint)["context_ref"])[:2]
    if prefix != original_prefix:
        raise ValueError("candidate source has different original messages")
    _plan_message_partition(prefix)
    identity = json.dumps([snapshot.event_id, checkpoint.event_id, summary_event.event_id, serialized])
    message_id = "candidate-handoff:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
    messages = [*prefix, HumanMessage(id=message_id, content=serialized)]
    _plan_message_partition(messages)
    return [message.model_copy(deep=True) for message in messages]
