"""Resolve recoverable snapshots from committed evidence and review decisions."""

from web_agent.storage.checkpoint import _source_checkpoint
from web_agent.shared.message_groups import _plan_message_partition
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import EventType


def snapshot_is_recoverable(events, snapshot):
    decision = None
    for event in events.iter_events(snapshot.thread_id, start_sequence=snapshot.sequence + 1):
        if event.event_type == EventType.ROUND_SNAPSHOT_REVIEW:
            item = events.load_content(event)
            if item["snapshot_id"] == snapshot.event_id:
                decision = item.get("status") == "reviewed" and item.get("progress") is True
        elif event.event_type == EventType.ROUND_SNAPSHOT_REVIEW_GRADE:
            item = events.load_content(event)
            if item["snapshot_id"] == snapshot.event_id:
                decision = item["grade"] == "progress"
    return bool(decision) and snapshot_evidence_available(events, snapshot)


def snapshot_evidence_available(events, snapshot):
    try:
        payload = events.load_content(snapshot)
        checkpoint = _source_checkpoint(events, snapshot.thread_id, payload["checkpoint_event_id"])
        if checkpoint.sequence >= snapshot.sequence:
            return False
        source = events.load_content(checkpoint)
        messages = ContextSnapshotStore(events.blob_store).load(content_ref=source["context_ref"])
        _plan_message_partition(messages)
        verified = {key: fact for key, fact in source["state"].get("facts", {}).items() if fact["kind"] == "verified"}
        superseded = {key for fact in verified.values() for key in fact.get("supersedes", [])}
        if not payload["fact_ids"] or payload["fact_ids"] != sorted(verified.keys() - superseded):
            return False
        for fact_id in payload["fact_ids"]:
            references = verified[fact_id]["evidence_refs"]
            if not references:
                return False
            for ref in references:
                event = events.get_event(ref)
                if event is None or event.thread_id != snapshot.thread_id or event.sequence > checkpoint.sequence:
                    return False
                events.load_content(event)
        return True
    except (ValueError, TypeError, KeyError, LookupError, OSError):
        return False


def latest_recoverable_snapshot(events, thread_id, *, before_sequence):
    candidates = [event for event in events.iter_events(thread_id, end_sequence=before_sequence - 1)
                  if event.event_type == EventType.ROUND_SNAPSHOT]
    return next((event for event in reversed(candidates) if snapshot_is_recoverable(events, event)), None)
