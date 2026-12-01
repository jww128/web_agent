"""Persisted orchestration for context preparation and replacement."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, messages_from_dict

from web_agent.runtime.rollback.summary import SUMMARY_SECTIONS, archive_branch_summary, prepare_branch_summary
from web_agent.runtime.rollback.candidate_request import prepare_candidate_request, _required_references
from web_agent.runtime.rollback.candidate_context import build_candidate_context
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import EventType
from web_agent.runtime.snapshots.progress import latest_recoverable_snapshot, snapshot_is_recoverable
from web_agent.context.preflight import preflight_request
from web_agent.observability.rollback_console import emit_progress, show_rollback_progress
from web_agent.domain.fact_fields import fact_field_registry


def settle_round(events, state, checkpoint, snapshot, *, can_continue, max_rollbacks=None,
                 on_progress=show_rollback_progress):
    control = deepcopy(state.get("branch_control") or {})
    control.setdefault("branch_id", "root")
    control.setdefault("start_sequence", 1)
    control.setdefault("rollback_count", 0)
    source = events.load_content(snapshot)
    round_number, fact_ids = source["round"], source["fact_ids"]
    if control.get("last_round") == round_number:
        return {"branch_control": control, "stall_count": state.get("stall_count", 0)}
    consecutive = control.get("last_round") == round_number - 1 and control.get("scanned", False)
    scanned = source.get("fact_scan_status") == "scanned"
    count = 0
    if scanned and consecutive and not set(fact_ids) - set(control.get("fact_ids", [])):
        count = state.get("stall_count", 0) + 1
    added = len(set(fact_ids) - set(control.get("fact_ids", []))) if scanned and consecutive else 0
    emit_progress(on_progress, "stall", status=source.get("fact_scan_status"), added=added,
                  count=count, baseline=scanned and not consecutive)
    control.update(last_round=round_number, fact_ids=fact_ids, scanned=scanned, preparation=None)
    if count >= 3 and can_continue and (max_rollbacks is None or control["rollback_count"] < max_rollbacks):
        emit_progress(on_progress, "trigger", branch_id=control["branch_id"], count=count)
        anchor = latest_recoverable_snapshot(events, snapshot.thread_id, before_sequence=snapshot.sequence)
        if anchor is None:
            control["last_outcome"] = "no_usable_snapshot"
            emit_progress(on_progress, "no_anchor")
        else:
            emit_progress(on_progress, "anchor", snapshot_id=anchor.event_id, round=events.load_content(anchor)["round"])
            control["preparation"] = {
                "key": f"rollback:{checkpoint.event_id}", "snapshot_event_id": anchor.event_id,
                "checkpoint_event_id": checkpoint.event_id,
                "branch_id": control["branch_id"], "start_sequence": control["start_sequence"],
            }
    elif count >= 3 and can_continue and max_rollbacks is not None:
        emit_progress(on_progress, "limit", count=control["rollback_count"], limit=max_rollbacks)
    return {"branch_control": control, "stall_count": count}


def summary_input(events, thread_id, descriptor):
    checkpoint = events.get_event(descriptor["checkpoint_event_id"])
    state = events.load_content(checkpoint)["state"]
    records = []
    for event in events.iter_events(thread_id, start_sequence=descriptor["start_sequence"], end_sequence=descriptor["end_sequence"]):
        if event.event_type != EventType.MESSAGE_SNAPSHOT:
            continue
        message = messages_from_dict([events.load_content(event)])[0]
        # BaseMessage.text selects official text blocks, excluding internal blocks.
        record = {"event_id": event.event_id, "sequence": event.sequence,
                  "message_id": message.id, "role": message.type, "text": message.text}
        if isinstance(message, AIMessage) and message.tool_calls:
            record["tool_call_ids"] = [call["id"] for call in message.tool_calls]
        if message.type == "tool":
            record["tool_call_id"] = message.tool_call_id
        records.append(record)
    return {"scope": descriptor, "facts": {key: state.get("facts", {})[key] for key in descriptor["fact_ids"]},
            "environment": state.get("environment", {}), "records": records}


def summary_instruction():
    return (
        "Summarize only the supplied committed records. Return one JSON object with lists "
        + ", ".join(SUMMARY_SECTIONS) + ". Each non-environment entry has text, fact_ids, event_ids. "
        "Keep overview nonempty. Cite supplied IDs. Separate unresolved questions and hypotheses. "
        "Each environment_changes entry has object_id, field, summary, changes, current_state, last_verified_state. "
        "Each change has before/after objects with known and value, outcome (changed/restored/unknown), event_ids. "
        "Current state has known, value, reason (confirmed/missing_result/conflicting_evidence/insufficient_evidence), event_ids. "
        "Last verified state has known, value, event_ids. Sort changes by event sequence. Preserve unknown outcomes. "
        "Use an empty environment_changes list when no environmental change is recorded."
    )


def _cached_compressor(events, thread_id, key, evaluate, on_progress=None):
    def invoke(handoff, mode):
        cache_key = f"{key}:compression:{mode}"
        saved = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=cache_key + ":finished")
        if saved is not None:
            result = events.load_content(saved)
            if result["status"] != "ready":
                raise RuntimeError("saved compression failed")
            emit_progress(on_progress, "compression_reused", mode=mode)
            return AIMessage(content=result["content"], response_metadata=result["metadata"])
        started = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=cache_key + ":started")
        if started is not None:
            emit_progress(on_progress, "compression_unknown", mode=mode)
            raise RuntimeError("compression outcome is unknown")
        events.append(thread_id=thread_id, event_type=EventType.ROLLBACK_COMPRESSION,
                      dedupe_key=cache_key + ":started", content={"mode": mode, "status": "started"})
        try:
            response = evaluate(deepcopy(handoff), mode)
            if (not isinstance(response, AIMessage) or not isinstance(response.content, str)
                    or response.tool_calls or response.invalid_tool_calls):
                raise ValueError("invalid compression reply")
            result = {"status": "ready", "content": response.content,
                      "metadata": {"finish_reason": response.response_metadata.get("finish_reason")}}
        except Exception as exc:
            events.append(thread_id=thread_id, event_type=EventType.ROLLBACK_COMPRESSION,
                          dedupe_key=cache_key + ":finished", content={"status": "failed", "error_type": type(exc).__name__})
            raise
        events.append(thread_id=thread_id, event_type=EventType.ROLLBACK_COMPRESSION,
                      dedupe_key=cache_key + ":finished", content=result)
        return response
    return invoke


def _use_batch_policy(events, thread_id, pending, legacy_key):
    """Preserve old successes/unknown attempts; reopen only known local budget failures."""
    ready = False
    budget_failures = 0
    has_legacy = events.get_by_dedupe_key(thread_id=thread_id,
        dedupe_key=f"branch-summary:{pending['key']}:scope") is not None
    for attempt in (1, 2):
        prefix = f"branch-summary:{pending['key']}:attempt:{attempt}"
        finished = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=prefix + ":finished")
        started = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=prefix + ":started")
        if finished is not None:
            value = events.load_content(finished)
            if value["status"] == "ready":
                ready = True
            elif value.get("reason") == "model_failed" and value.get("error_type") == "ContextBudgetExceeded":
                budget_failures += 1
            else:
                return False
        elif started is not None:
            return False
    legacy = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=legacy_key)
    if legacy is not None:
        value = events.load_content(legacy)
        if value["status"] == "ready" or value.get("reason") != "model_failed":
            return False
        has_legacy = True
    return not ready and (not has_legacy or budget_failures == 2)


def prepare_rollback(events, state, *, thread_id, input_budget, evaluate, request_builder, compress,
                     on_progress=show_rollback_progress, summary_batcher=None):
    pending = state["branch_control"]["preparation"]
    emit_progress(on_progress, "prepare_started", branch_id=pending["branch_id"], checkpoint_id=pending["checkpoint_event_id"])
    key = pending["key"] + f":budget-{input_budget}"
    if summary_batcher is not None and _use_batch_policy(events, thread_id, pending, key):
        policy_key = "branch-summary-policy:" + pending["key"]
        policy = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=policy_key)
        if policy is not None and events.load_content(policy) != {"policy": summary_batcher.policy_id}:
            raise ValueError("pending branch summary policy changed; restore its original configuration")
        suffix = ":branch-batches-v1:" + summary_batcher.policy_id
        key += suffix
        summary_key = pending["key"] + suffix
    else:
        summary_batcher = None
        policy_key = None
        summary_key = pending["key"]
    saved = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=key)
    if saved is not None:
        result = events.load_content(saved)
        if result["status"] != "ready":
            emit_progress(on_progress, "candidate_failed", reason=result["reason"])
            return SimpleNamespace(ok=False, reason=result["reason"], messages=())
        emit_progress(on_progress, "candidate_reused")
        messages = ContextSnapshotStore(events.blob_store).load(content_ref=result["context_ref"])
        body = json.loads(messages[2].content)
        anchor = events.get_event(pending["snapshot_event_id"])
        if anchor is None or not snapshot_is_recoverable(events, anchor):
            return SimpleNamespace(ok=False, reason="no_usable_snapshot", messages=())
        try:
            build_candidate_context(
                events, thread_id=thread_id, snapshot_event_id=pending["snapshot_event_id"],
                checkpoint_event_id=pending["checkpoint_event_id"], summary_event_id=result["summary_event_id"],
                summary_history_ref=body["summary_ref"], closed_branches=body.get("closed_branches"),
            )
        except (ValueError, KeyError, TypeError, OSError, LookupError):
            return SimpleNamespace(ok=False, reason="candidate_source_invalid", messages=())
        check = preflight_request(request_builder(messages), input_budget=input_budget,
                                  required_references=_required_references(body), events=events,
                                  thread_id=thread_id, checkpoint_event_id=pending["checkpoint_event_id"])
        emit_progress(on_progress, "preflight", check=check, budget=input_budget)
        return SimpleNamespace(ok=check.ok, reason=check.reason, messages=messages)
    anchor = events.get_event(pending["snapshot_event_id"])
    if anchor is None or not snapshot_is_recoverable(events, anchor):
        result = {"status": "failed", "reason": "no_usable_snapshot"}
    else:
        if summary_batcher is not None:
            events.append(thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_POLICY,
                          dedupe_key=policy_key, content={"policy": summary_batcher.policy_id})
        summary = prepare_branch_summary(
            events, thread_id=thread_id, summary_key=summary_key, branch_id=pending["branch_id"],
            checkpoint_event_id=pending["checkpoint_event_id"], start_sequence=pending["start_sequence"], evaluate=evaluate,
            on_progress=on_progress, batcher=summary_batcher,
        )
        summary_result = events.load_content(summary)
        if summary_result["status"] != "ready":
            result = {"status": "failed", "reason": summary_result["reason"]}
        else:
            history_ref = archive_branch_summary(events, thread_id, summary.event_id)
            closed_branches = [*state["branch_control"].get("closed_branches", []), {
                "branch_id": pending["branch_id"], "continue_allowed": False,
                "direction": [entry["text"] for entry in summary_result["summary"]["overview"]],
                "summary_ref": history_ref,
            }]
            emit_progress(on_progress, "candidate_started")
            candidate = prepare_candidate_request(
                events, thread_id=thread_id, snapshot_event_id=pending["snapshot_event_id"],
                checkpoint_event_id=pending["checkpoint_event_id"], summary_event_id=summary.event_id,
                input_budget=input_budget, request_builder=request_builder, summary_history_ref=history_ref,
                closed_branches=closed_branches,
                compress_handoff=_cached_compressor(events, thread_id, key, compress, on_progress),
                on_progress=on_progress,
            )
            if candidate.ok:
                context_ref = ContextSnapshotStore(events.blob_store).save(messages=candidate.messages)
                result = {"status": "ready", "context_ref": context_ref, "summary_event_id": summary.event_id}
            else:
                result = {"status": "failed", "reason": candidate.reason}
    events.append(thread_id=thread_id, event_type=EventType.ROLLBACK_PREPARED, dedupe_key=key, content=result)
    if result["status"] != "ready":
        emit_progress(on_progress, "candidate_failed", reason=result["reason"])
        return SimpleNamespace(ok=False, reason=result["reason"], messages=())
    emit_progress(on_progress, "candidate_ready")
    return SimpleNamespace(ok=True, reason=None, messages=list(candidate.messages))


def replacement_update(state, prepared):
    from langchain_core.messages import RemoveMessage
    control = deepcopy(state["branch_control"])
    pending = control.pop("preparation")
    new_id = "branch:" + hashlib.sha256(pending["key"].encode()).hexdigest()[:20]
    control.update(branch_id=new_id, parent_branch_id=pending["branch_id"],
                   parent_snapshot_id=pending["snapshot_event_id"],
                   rollback_count=control["rollback_count"] + 1, last_outcome="switched")
    control["closed_branches"] = json.loads(prepared.messages[2].content).get("closed_branches", [])
    return {
        "messages": [*[RemoveMessage(id=message.id) for message in state["messages"][2:]], *prepared.messages[2:]],
        "branch_control": control, "stall_count": 0, "summary": "", "summary_ref": None,
        "context_control": {}, "epoch": state.get("epoch", 0) + 1,
        "rag_context": {},
        "rag_control": {"quota": deepcopy(state.get("rag_control", {}).get("quota", {}))},
        "recon_iteration": 0, "exploit_iteration": 0, "round_progress": {}, "attack_plan": "",
    }
