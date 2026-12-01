"""Prepare and preflight a candidate request using injected serialization and compression."""

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from web_agent.runtime.rollback.summary import _unique_pairs, _validate_summary
from web_agent.runtime.rollback.candidate_context import build_candidate_context
from web_agent.storage.events import EventStore
from web_agent.context.preflight import RequestPreflightResult, preflight_request
from web_agent.observability.rollback_console import emit_progress


@dataclass(frozen=True, slots=True)
class CandidateRequestResult:
    reason: str | None = None
    messages: tuple[BaseMessage, ...] = ()
    request: dict[str, Any] | None = None
    preflight: RequestPreflightResult | None = None
    compression_passes: int = 0

    @property
    def ok(self) -> bool:
        return self.reason is None


def _compress_handoff(response, original, events, thread_id, scope):
    if not isinstance(response, AIMessage) or not isinstance(response.content, str):
        raise ValueError("invalid_handoff")
    handoff = json.loads(response.content, object_pairs_hook=_unique_pairs)
    if not isinstance(handoff, dict) or set(handoff) != set(original):
        raise ValueError("invalid_handoff")
    wrapped = {**handoff, "hypotheses": [], "environment_changes": []}
    checked = _validate_summary(
        response.model_copy(update={"content": json.dumps(wrapped, allow_nan=False)}),
        events, thread_id, scope, {},
    )
    for section, entries in original.items():
        if bool(entries) != bool(checked[section]):
            raise ValueError("invalid_handoff")
        for field in ("fact_ids", "event_ids"):
            before = {ref for entry in entries for ref in entry[field]}
            after = {ref for entry in checked[section] for ref in entry[field]}
            if before != after:
                raise ValueError("invalid_handoff")
    reduced = {key: checked[key] for key in original}
    if len(json.dumps(reduced).encode("utf-8")) >= len(json.dumps(original).encode("utf-8")):
        raise ValueError("handoff_did_not_shrink")
    return reduced


def _required_references(body):
    refs = [ref for fact in body["facts"] for ref in fact["evidence_refs"]]
    for item in body["environment"].values():
        refs.extend(item["current_state"]["event_ids"])
        refs.extend(item["last_verified_state"]["event_ids"])
    for entries in body["handoff"].values():
        refs.extend(ref for entry in entries for ref in entry["event_ids"])
    return list(dict.fromkeys(refs))


def prepare_candidate_request(
    events: EventStore,
    *,
    thread_id: str,
    snapshot_event_id: str,
    checkpoint_event_id: str,
    summary_event_id: str,
    input_budget: int,
    request_builder: Callable[[list[BaseMessage]], dict[str, Any]],
    compress_handoff: Callable[[dict[str, Any], str], BaseMessage] | None = None,
    summary_history_ref: dict[str, str] | None = None,
    closed_branches: list[dict] | None = None,
    on_progress: Callable[[str, dict[str, Any]], None] | None = None,
) -> CandidateRequestResult:
    """Return a ready request or a failure, preserving the active Checkpoint.

    The builder supplies the complete serialized model request. The optional
    compressor receives only handoff data and a normal/emergency mode name.
    """
    if type(input_budget) is not int or input_budget <= 0:
        raise ValueError("input_budget must be a positive integer")
    sources = dict(thread_id=thread_id, snapshot_event_id=snapshot_event_id,
                   checkpoint_event_id=checkpoint_event_id, summary_event_id=summary_event_id,
                   summary_history_ref=summary_history_ref, closed_branches=closed_branches)
    try:
        messages = build_candidate_context(events, **sources)
        body = json.loads(messages[2].content)
        saved = events.load_content(events.get_event(summary_event_id))
        scope = events.load_content(events.get_event(saved["scope_id"]))
    except (ValueError, TypeError, KeyError, LookupError, OSError):
        return CandidateRequestResult("candidate_source_invalid")

    passes = 0
    for mode in (None, "normal", "emergency"):
        if mode is not None:
            if compress_handoff is None:
                return CandidateRequestResult("input_budget_exceeded", preflight=check, compression_passes=passes)
            passes += 1
            emit_progress(on_progress, "compression_started", mode=mode)
            try:
                response = compress_handoff(deepcopy(body["handoff"]), mode)
            except Exception:
                return CandidateRequestResult("handoff_compression_failed", compression_passes=passes)
            try:
                body["handoff"] = _compress_handoff(response, body["handoff"], events, thread_id, scope)
                emit_progress(on_progress, "compression_finished", mode=mode)
                content = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                identity = hashlib.sha256(content.encode("utf-8")).hexdigest()
                messages[2] = messages[2].model_copy(update={"id": f"candidate-handoff:{identity}", "content": content})
            except (ValueError, TypeError, KeyError, LookupError, OSError, RecursionError):
                return CandidateRequestResult("invalid_compressed_handoff", compression_passes=passes)

        try:
            request = deepcopy(request_builder([message.model_copy(deep=True) for message in messages]))
            json.dumps(request, allow_nan=False)
            wire = request["messages"]
            expected_roles = ("system", "user", "user")
            if len(wire) < 3 or any(
                wire[index].get("role") != role or wire[index].get("content") != messages[index].content
                for index, role in enumerate(expected_roles)
            ):
                raise ValueError("request builder changed the candidate messages")
        except Exception:
            return CandidateRequestResult("request_builder_failed", compression_passes=passes)
        check = preflight_request(
            request, input_budget=input_budget, required_references=_required_references(body),
            events=events, thread_id=thread_id, checkpoint_event_id=checkpoint_event_id,
        )
        if check.ok:
            # Summary artifacts are created after their source Checkpoint.
            check = preflight_request(
                request, input_budget=input_budget, required_references=[summary_event_id],
                events=events, thread_id=thread_id,
            )
        emit_progress(on_progress, "preflight", check=check, budget=input_budget)
        if check.ok:
            try:
                build_candidate_context(events, **sources)
            except (ValueError, TypeError, KeyError, LookupError, OSError):
                return CandidateRequestResult("candidate_source_invalid", compression_passes=passes)
            return CandidateRequestResult(
                messages=tuple(messages), request=request, preflight=check, compression_passes=passes,
            )
        if check.reason != "input_budget_exceeded":
            return CandidateRequestResult(check.reason, preflight=check, compression_passes=passes)
    return CandidateRequestResult("input_budget_exceeded", preflight=check, compression_passes=passes)
