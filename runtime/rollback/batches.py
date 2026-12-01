"""Full-coverage branch input partitioning and committed incremental summaries."""

import hashlib
import json
from copy import deepcopy

from httpx import TimeoutException
from openai import APITimeoutError

from web_agent.context.summary_batches import SummaryBatchError, fold_summary_groups
from web_agent.storage.events import EventType
from web_agent.observability.rollback_console import emit_progress


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


class _BatchFailure(Exception):
    def __init__(self, outcome):
        self.outcome = outcome


def _groups(records):
    groups = []
    position = 0
    while position < len(records):
        record = records[position]
        count = len(record.get("tool_call_ids", [])) if record.get("role") == "ai" else 0
        group = deepcopy(records[position:position + count + 1])
        if count and (len(group) != count + 1 or any(r.get("role") != "tool" for r in group[1:]) or
                      len({r.get("tool_call_id") for r in group[1:]}) != count or
                      {r.get("tool_call_id") for r in group[1:]} != set(record["tool_call_ids"])):
            raise SummaryBatchError("incomplete_tool_pairs")
        if count:
            group_id = _hash([r["event_id"] for r in group])
            for item in group:
                item["message_group"] = group_id
        groups.append(group)
        position += len(group)
    return groups


def _split(group, previous):
    if len(group) > 1:
        middle = len(group) // 2
        return [group[:middle], group[middle:]]
    record = group[0]
    text = record["text"]
    if len(text) < 2:
        raise SummaryBatchError("summary_input_too_large")
    span = record.get("text_span", {"start": 0, "end": len(text), "total": len(text)})
    middle = len(text) // 2
    return [[{**record, "text": text[start:end], "text_span": {
        "start": span["start"] + start, "end": span["start"] + end, "total": span["total"],
    }}] for start, end in ((0, middle), (middle, len(text)))]


def _preserve_history(previous, summary):
    if previous is None:
        return
    def refs(value, field):
        return {ref for section, entries in value.items() if section != "environment_changes"
                for entry in entries for ref in entry[field]}
    if any(not refs(previous, field) <= refs(summary, field) for field in ("fact_ids", "event_ids")):
        raise SummaryBatchError("summary_history_lost")
    environment = {item["field"]: item for item in summary["environment_changes"]}
    for old in previous["environment_changes"]:
        new = environment.get(old["field"])
        if (new is None or new["object_id"] != old["object_id"]
                or new["changes"][:len(old["changes"])] != old["changes"]):
            raise SummaryBatchError("summary_history_lost")


class BranchSummaryBatcher:
    def __init__(self, *, payload, make_request, measure, invoke, input_limit, output_limit, model_name):
        self.payload, self.make_request, self.measure, self.invoke = payload, make_request, measure, invoke
        self.input_limit = input_limit
        self.policy_id = _hash({"version": 1, "input_limit": input_limit, "output_limit": output_limit,
                               "model_name": model_name, "attempts_per_batch": 2})[:24]

    def prepare(self, events, thread_id, scope, scope_event, validate, on_progress):
        from web_agent.context.errors import ContextBudgetExceeded
        key = f"branch-summary-batches:{scope_event.event_id}"
        events.append(thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_POLICY,
                      dedupe_key=key + ":policy", content={"policy": self.policy_id})
        final_key = key + ":finished"
        saved = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=final_key)
        if saved is not None:
            data = events.load_content(saved)
            if saved.event_type != EventType.BRANCH_SUMMARY_FINISHED or data.get("scope_id") != scope_event.event_id:
                raise ValueError("branch summary final identity collision")
            emit_progress(on_progress, "summary_batches_reused")
            return saved
        completed = 0

        def build(groups, previous):
            messages = self.make_request({**fixed, "records": [r for group in groups for r in group],
                                          "existing_summary": previous})
            return messages, self.measure(messages)

        def run(groups, previous):
            nonlocal completed
            index = completed + 1
            messages, measurement = build(groups, previous)
            binding = {"scope_id": scope_event.event_id, "batch": index, "policy": self.policy_id,
                       "request_hash": _hash([m.model_dump(mode="json") for m in messages]),
                       "previous_hash": _hash(previous)}
            for attempt in (1, 2):
                attempt_key = f"{key}:batch:{index}:attempt:{attempt}"
                started = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=attempt_key + ":started")
                finished = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=attempt_key + ":finished")
                if started is not None and (started.event_type != EventType.BRANCH_SUMMARY_BATCH_STARTED
                                            or events.load_content(started) != binding):
                    raise ValueError("branch summary batch identity collision")
                if finished is not None:
                    outcome = events.load_content(finished)
                    if (finished.event_type != EventType.BRANCH_SUMMARY_BATCH_FINISHED
                            or outcome["binding"] != binding or outcome["attempt"] != attempt):
                        raise ValueError("branch summary result identity collision")
                    if outcome["status"] == "ready":
                        summary = json.loads(_json(validate(outcome["summary"], final=False)))
                        _preserve_history(previous, summary)
                        completed += 1
                        emit_progress(on_progress, "summary_batch_reused", batch=index)
                        return summary
                elif started is not None:
                    outcome = {"status": "failed", "reason": "interrupted_attempt"}
                else:
                    events.append(thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_BATCH_STARTED,
                                  dedupe_key=attempt_key + ":started", content=binding)
                    emit_progress(on_progress, "summary_batch_started", batch=index, attempt=attempt)
                    try:
                        response = self.invoke(messages)
                        summary = json.loads(_json(validate(response, final=False)))
                        _preserve_history(previous, summary)
                    except (TimeoutError, TimeoutException, APITimeoutError) as exc:
                        outcome = {"status": "failed", "reason": "summary_timeout", "error_type": type(exc).__name__}
                    except SummaryBatchError as exc:
                        outcome = {"status": "failed", "reason": str(exc)}
                    except ContextBudgetExceeded:
                        outcome = {"status": "failed", "reason": "summary_input_too_large"}
                    except ValueError as exc:
                        reason = str(exc) if str(exc) in {
                            "invalid_summary", "summary_truncated", "invalid_reference", "invalid_environment_summary",
                            "invalid_environment_order", "unreadable_reference"} else "model_failed"
                        outcome = {"status": "failed", "reason": reason, "error_type": type(exc).__name__}
                    except (OSError, LookupError) as exc:
                        outcome = {"status": "failed", "reason": "model_failed", "error_type": type(exc).__name__}
                    except Exception as exc:
                        outcome = {"status": "failed", "reason": "model_failed", "error_type": type(exc).__name__}
                    else:
                        outcome = {"status": "ready", "summary": summary}
                if finished is None:
                    events.append(thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_BATCH_FINISHED,
                                  dedupe_key=attempt_key + ":finished",
                                  content={"binding": binding, "attempt": attempt, **outcome})
                if outcome["status"] == "ready":
                    completed += 1
                    emit_progress(on_progress, "summary_batch_finished", batch=index)
                    return summary
                emit_progress(on_progress, "summary_batch_failed", batch=index, attempt=attempt,
                              reason=outcome["reason"], error_type=outcome.get("error_type"))
                if outcome["reason"] in ("interrupted_attempt", "summary_input_too_large"):
                    raise _BatchFailure(outcome)
            raise _BatchFailure(outcome)

        try:
            payload = self.payload(deepcopy(scope))
            fixed = {key: value for key, value in payload.items() if key != "records"}
            summary = fold_summary_groups(_groups(payload["records"]), None, build=build, run=run,
                                          resize=_split, input_limit=self.input_limit)
            summary = validate(summary, final=True)
        except SummaryBatchError as exc:
            outcome = {"status": "failed", "reason": str(exc)}
        except _BatchFailure as exc:
            outcome = {k: v for k, v in exc.outcome.items() if k not in ("summary", "binding", "attempt")}
        else:
            outcome = {"status": "ready", "summary": summary}
        result = events.append(thread_id=thread_id, event_type=EventType.BRANCH_SUMMARY_FINISHED,
            dedupe_key=final_key, content={"schema_version": 1, "scope_id": scope_event.event_id,
                                         "completed_batches": completed, **outcome})
        emit_progress(on_progress, "summary_batches_finished", batches=completed, status=outcome["status"],
                      reason=outcome.get("reason"), input_limit=self.input_limit)
        return result
