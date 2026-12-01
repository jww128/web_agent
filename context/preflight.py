"""Read-only checks of an already serialized request."""

from collections.abc import Sequence
from dataclasses import dataclass
from sqlite3 import Error as SQLiteError
from typing import Any, Literal

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _reference
from web_agent.storage.checkpoint import _source_checkpoint
from web_agent.shared.message_groups import _validate_tool_pairs
from web_agent.shared.input_budget import _estimate_serialized_input
from web_agent.storage.events import EventStore


_ReferenceFailure = Literal["unreadable_reference", "reference_outside_checkpoint"]


@dataclass(frozen=True, slots=True)
class RequestPreflightResult:
    reason: Literal[
        "invalid_request", "incomplete_tool_pairs", "input_budget_exceeded", "invalid_checkpoint",
    ] | _ReferenceFailure | None = None
    estimated_input: int | None = None
    reference_index: int | None = None

    @property
    def ok(self) -> bool:
        return self.reason is None


def _reference_failure(
    events: EventStore, thread_id: str, reference: str | dict[str, str], end_sequence: int | None,
) -> _ReferenceFailure | None:
    try:
        if isinstance(reference, str):
            event = events.get_event(reference)
            if event is None or event.thread_id != thread_id:
                return "unreadable_reference"
            if end_sequence is not None and event.sequence > end_sequence:
                return "reference_outside_checkpoint"
            events.load_content(event)
            return None
        archived = _HistoryArchiveStore(events).read_available(
            thread_id=thread_id, reference=_reference(reference), end_sequence=end_sequence,
        )
        if archived.reason == "outside_committed_range":
            return "reference_outside_checkpoint"
        return None if archived.message is not None else "unreadable_reference"
    except (LookupError, OSError, ValueError, TypeError, RecursionError, SQLiteError):
        return "unreadable_reference"


def preflight_request(
    request: dict[str, Any],
    *,
    input_budget: int,
    required_references: Sequence[str | dict[str, str]] = (),
    events: EventStore | None = None,
    thread_id: str | None = None,
    checkpoint_event_id: str | None = None,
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

    if required_references or checkpoint_event_id is not None:
        if events is None or not isinstance(thread_id, str) or not thread_id:
            raise ValueError("reference or checkpoint checks need an event store and a thread id")
        end_sequence = None
        if checkpoint_event_id is not None:
            try:
                end_sequence = _source_checkpoint(events, thread_id, checkpoint_event_id).sequence
            except (OSError, ValueError, SQLiteError):
                return RequestPreflightResult("invalid_checkpoint", estimated_input)
        for index, reference in enumerate(required_references):
            reason = _reference_failure(events, thread_id, reference, end_sequence)
            if reason is not None:
                return RequestPreflightResult(reason, estimated_input, index)
    return RequestPreflightResult(estimated_input=estimated_input)
