"""Read-only checks of an already serialized request."""

from collections.abc import Sequence
from dataclasses import dataclass
from sqlite3 import Error as SQLiteError
from typing import Any, Literal

from web_agent._history_archive import _HistoryArchiveStore, _reference
from web_agent.context import _validate_tool_pairs
from web_agent.context_runtime import _estimate_serialized_input
from web_agent.event_store import EventStore


@dataclass(frozen=True, slots=True)
class RequestPreflightResult:
    reason: Literal[
        "invalid_request", "incomplete_tool_pairs", "unreadable_reference", "input_budget_exceeded",
    ] | None = None
    estimated_input: int | None = None
    reference_index: int | None = None

    @property
    def ok(self) -> bool:
        return self.reason is None


def _reference_is_readable(events: EventStore, thread_id: str, reference: str | dict[str, str]) -> bool:
    try:
        if isinstance(reference, str):
            event = events.get_event(reference)
            if event is None or event.thread_id != thread_id:
                return False
            events.load_content(event)
            return True
        archived = _HistoryArchiveStore(events).read_available(thread_id=thread_id, reference=_reference(reference))
        return archived.message is not None
    except (LookupError, OSError, ValueError, TypeError, RecursionError, SQLiteError):
        return False


def preflight_request(
    request: dict[str, Any],
    *,
    input_budget: int,
    required_references: Sequence[str | dict[str, str]] = (),
    events: EventStore | None = None,
    thread_id: str | None = None,
) -> RequestPreflightResult:
    """Check the complete outgoing payload and any explicitly required stored references."""
    if type(input_budget) is not int or input_budget <= 0:
        raise ValueError("input_budget must be a positive integer")

    messages = request.get("messages") if isinstance(request, dict) else None
    if not isinstance(messages, (list, tuple)) or not messages or any(
        not isinstance(message, dict) or not isinstance(message.get("role"), str) or not message["role"]
        for message in messages
    ):
        return RequestPreflightResult("invalid_request")
    try:
        _validate_tool_pairs(messages)
    except ValueError:
        return RequestPreflightResult("incomplete_tool_pairs")
    except (TypeError, AttributeError):
        return RequestPreflightResult("invalid_request")

    try:
        estimated_input = _estimate_serialized_input(request, len(messages))
    except (TypeError, ValueError, RecursionError):
        return RequestPreflightResult("invalid_request")
    if estimated_input > input_budget:
        return RequestPreflightResult("input_budget_exceeded", estimated_input)

    if required_references:
        if events is None or not isinstance(thread_id, str) or not thread_id:
            raise ValueError("required references need an event store and a thread id")
        for index, reference in enumerate(required_references):
            if not _reference_is_readable(events, thread_id, reference):
                return RequestPreflightResult("unreadable_reference", estimated_input, index)
    return RequestPreflightResult(estimated_input=estimated_input)
