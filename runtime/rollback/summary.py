"""Validate and save a structured summary of a fixed committed event range."""

import json
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from httpx import TimeoutException
from langchain_core.messages import AIMessage, BaseMessage
from openai import APITimeoutError

from web_agent.storage.checkpoint import _source_checkpoint
from web_agent.storage.events import EventRecord, EventStore, EventType
from web_agent.domain.environment import validate_environment_changes
from web_agent.observability.rollback_console import emit_progress
from web_agent.storage.history.archive import _HistoryArchiveStore
from langchain_core.messages import HumanMessage, SystemMessage
from web_agent.context.summary_batches import SummaryBatchError


SUMMARY_SECTIONS = (
    "overview", "attempts", "open_questions", "hypotheses", "environment_changes",
)
_VALIDATION_REASONS = {
    "invalid_summary", "summary_truncated", "invalid_reference",
    "invalid_environment_summary", "invalid_environment_order",
}


def archive_branch_summary(events: EventStore, thread_id: str, summary_event_id: str) -> dict[str, str]:
    event = events.get_event(summary_event_id)
    if event is None or event.thread_id != thread_id or event.event_type != EventType.BRANCH_SUMMARY_FINISHED:
        raise ValueError("invalid summary event")
    saved = events.load_content(event)
    if saved["status"] != "ready":
        raise ValueError("summary is not ready")
    message_id = f"branch-summary:{summary_event_id}"
    archive = _HistoryArchiveStore(events).archive(
        thread_id=thread_id, archive_key=message_id, keep_recent=0,
        messages=[SystemMessage(id=message_id + ":system", content="Saved structured records."),
                  HumanMessage(id=message_id + ":task", content="Branch summary archive."),
                  AIMessage(id=message_id, content=json.dumps(saved["summary"], ensure_ascii=False))],
    )
    return {"archive_event_id": archive.event_id, "message_id": message_id}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate summary field")
        result[key] = value
    return result


def _validate_summary(
    response: BaseMessage, events: EventStore, thread_id: str, scope: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(response, AIMessage):
        raise ValueError("invalid_summary")
    if response.response_metadata.get("finish_reason") == "length":
        raise ValueError("summary_truncated")
    if response.tool_calls or response.invalid_tool_calls or not isinstance(response.content, str):
        raise ValueError("invalid_summary")
    try:
        result = json.loads(response.content, object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid_summary") from exc
    if not isinstance(result, dict) or set(result) != set(SUMMARY_SECTIONS):
        raise ValueError("invalid_summary")
    if not result["overview"]:
        raise ValueError("invalid_summary")
    fact_ids = set(scope["fact_ids"])

    def event_sequence(event_id, baseline=False):
        event = events.get_event(event_id)
        lower_bound = 1 if baseline else scope["start_sequence"]
        if event is None or event.thread_id != thread_id or not lower_bound <= event.sequence <= scope["end_sequence"]:
            raise ValueError("invalid_reference")
        events.load_content(event)
        return event.sequence

    for section in SUMMARY_SECTIONS:
        entries = result[section]
        if not isinstance(entries, list):
            raise ValueError("invalid_summary")
        if section == "environment_changes" and scope.get("summary_schema_version", 1) >= 2:
            result[section] = validate_environment_changes(entries, environment, event_sequence)
            continue
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"text", "fact_ids", "event_ids"}:
                raise ValueError("invalid_summary")
            if not isinstance(entry["text"], str) or not entry["text"].strip():
                raise ValueError("invalid_summary")
            for field in ("fact_ids", "event_ids"):
                refs = entry[field]
                if (
                    not isinstance(refs, list)
                    or any(not isinstance(ref, str) or not ref for ref in refs)
                    or len(set(refs)) != len(refs)
                ):
                    raise ValueError("invalid_summary")
            if not entry["fact_ids"] and not entry["event_ids"]:
                raise ValueError("invalid_reference")
            if not set(entry["fact_ids"]) <= fact_ids:
                raise ValueError("invalid_reference")
            for event_id in entry["event_ids"]:
                event = events.get_event(event_id)
                if (
                    event is None or event.thread_id != thread_id
                    or not scope["start_sequence"] <= event.sequence <= scope["end_sequence"]
                ):
                    raise ValueError("invalid_reference")
                events.load_content(event)
    return result


def prepare_branch_summary(
    events: EventStore,
    *,
    thread_id: str,
    summary_key: str,
    branch_id: str,
    checkpoint_event_id: str,
    start_sequence: int,
    evaluate: Callable[[dict[str, Any]], BaseMessage],
    on_progress: Callable[[str, dict[str, Any]], None] | None = None,
    batcher=None,
) -> EventRecord:
    """Use durable batches when supplied; legacy evaluation reserves at most two attempts.

    The injected evaluator supplies the model input and returns its official JSON
    response. Its descriptor fixes the committed input range across recovery.
    A started attempt without a saved result remains consumed after interruption.
    """
    if any(not isinstance(value, str) or not value for value in (thread_id, summary_key, branch_id)):
        raise ValueError("thread, summary and branch identifiers must be non-empty")
    checkpoint = _source_checkpoint(events, thread_id, checkpoint_event_id)
    if type(start_sequence) is not int or not 1 <= start_sequence <= checkpoint.sequence:
        raise ValueError("invalid summary sequence range")
    state = events.load_content(checkpoint)["state"]
    verified = {key: fact for key, fact in state.get("facts", {}).items() if fact["kind"] == "verified"}
    superseded = {key for fact in verified.values() for key in fact.get("supersedes", [])}
    scope = {
        "schema_version": 1, "branch_id": branch_id, "checkpoint_event_id": checkpoint.event_id,
        "start_sequence": start_sequence, "end_sequence": checkpoint.sequence,
        "fact_ids": sorted(verified.keys() - superseded),
    }
    prefix = f"branch-summary:{summary_key}"
    existing_scope = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"{prefix}:scope")
    if existing_scope is not None:
        stored_scope = events.load_content(existing_scope)
        version = stored_scope.get("summary_schema_version", 1)
        if version not in (1, 2):
            raise ValueError("unsupported summary schema version")
        if "summary_schema_version" in stored_scope:
            scope["summary_schema_version"] = version
    else:
        scope["summary_schema_version"] = 2
    scope_event = events.append(
        thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_SCOPE,
        dedupe_key=f"{prefix}:scope", content=scope,
    )
    if batcher is not None:
        def validate(value, *, final):
            response = AIMessage(content=json.dumps(value, ensure_ascii=False, allow_nan=False)) if isinstance(value, dict) else value
            try:
                normalized = _validate_summary(response, events, thread_id, scope,
                                               state.get("environment", {}) if final else {})
            except ValueError as exc:
                reason = str(exc) if str(exc) in _VALIDATION_REASONS else "invalid_summary"
                raise SummaryBatchError(reason) from exc
            except (LookupError, OSError) as exc:
                raise SummaryBatchError("unreadable_reference") from exc
            # Keep the validated draft: final environment projections must not leak into earlier prefixes.
            return normalized if final else json.loads(response.content, object_pairs_hook=_unique_pairs)
        return batcher.prepare(events, thread_id, scope, scope_event, validate, on_progress)
    for attempt in (1, 2):
        attempt_key = f"{prefix}:attempt:{attempt}"
        finished = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"{attempt_key}:finished")
        if finished is not None:
            stored = events.load_content(finished)
            if stored["status"] == "ready":
                emit_progress(on_progress, "summary_reused", attempt=attempt)
                return finished
            emit_progress(on_progress, "summary_failed", attempt=attempt, reason=stored["reason"], reused=True)
            continue
        started = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"{attempt_key}:started")
        if started is None:
            events.append(
                thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_STARTED,
                dedupe_key=f"{attempt_key}:started", content={"scope_id": scope_event.event_id, "attempt": attempt},
            )
            emit_progress(on_progress, "summary_started", attempt=attempt)
            try:
                response = evaluate({**deepcopy(scope), "attempt": attempt})
            except (TimeoutError, TimeoutException, APITimeoutError):
                outcome = {"status": "failed", "reason": "summary_timeout"}
            except Exception as exc:
                outcome = {"status": "failed", "reason": "model_failed", "error_type": type(exc).__name__}
            else:
                try:
                    summary = _validate_summary(response, events, thread_id, scope, state.get("environment", {}))
                except ValueError as exc:
                    reason = str(exc) if str(exc) in _VALIDATION_REASONS else "invalid_summary"
                    outcome = {"status": "failed", "reason": reason}
                except (LookupError, OSError):
                    outcome = {"status": "failed", "reason": "unreadable_reference"}
                else:
                    outcome = {"status": "ready", "summary": summary}
        else:
            outcome = {"status": "failed", "reason": "interrupted_attempt"}
        finished = events.append(
            thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_FINISHED,
            dedupe_key=f"{attempt_key}:finished",
            content={"schema_version": 1, "scope_id": scope_event.event_id, "attempt": attempt, **outcome},
        )
        if outcome["status"] == "ready":
            emit_progress(on_progress, "summary_finished", attempt=attempt,
                          environment_count=len(outcome["summary"]["environment_changes"]))
            return finished
        emit_progress(on_progress, "summary_failed", attempt=attempt, reason=outcome["reason"])
    return events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"{prefix}:attempt:2:finished")
