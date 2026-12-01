"""Recognize published RAG references without reading knowledge body blobs."""

import re

from web_agent.domain.history import _reference
from web_agent.storage.events import EventType


_CARD_ID = re.compile(r"rag-card:[0-9a-f]{64}")


def is_rag_reference(events, thread_id, reference, *, _depth=0):
    """A missing body does not change the quota class of a known knowledge reference."""
    archive = events.get_event(reference.archive_event_id)
    if archive is not None and (archive.thread_id != thread_id or archive.event_type != EventType.MESSAGE_ARCHIVE):
        return False
    if (archive is not None and _CARD_ID.fullmatch(reference.message_id)
            and archive.dedupe_key == "message-archive:" + reference.message_id):
        return True
    known_ids = set()
    for event in events.iter_events(thread_id):
        if event.event_type == EventType.RAG_QUERY_STARTED:
            known_ids.add("rag-candidates:" + event.event_id)
        elif event.event_type == EventType.RAG_PREPARED:
            known_ids.add("rag-material:" + event.event_id)
        elif event.event_type == EventType.TOOL_RESULT and event.metadata.get("tool_name") == "knowledge_retrieve":
            message_id = event.metadata.get("message_id")
            if isinstance(message_id, str):
                known_ids.add(message_id)
        elif event.event_type == EventType.RAG_QUERY_FINISHED:
            try:
                data = events.load_content(event)
                for candidate in data.get("candidates", []):
                    if candidate.get("reference") == reference.to_dict():
                        return True
                    known_ids.add(candidate.get("reference", {}).get("message_id"))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
    if reference.message_id in known_ids:
        return True
    if archive is not None and _depth == 0:
        try:
            data = events.load_content(archive)
            for entry in data.get("entries", []):
                if entry.get("message_id") == reference.message_id and entry.get("kind") == "reference":
                    return is_rag_reference(events, thread_id, _reference(entry["origin"]), _depth=1)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    return False
