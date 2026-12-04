"""Best-effort node attempts, call links and content-free assembly provenance.

The journal never decides execution or recovery. Existing mandatory persistence
retains its failure semantics. No prompts, message bodies or reasoning are copied.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import hashlib
import json
import logging
import os
import time
import uuid

from langchain_core.messages import message_to_dict
from langchain_core.runnables import RunnableLambda

from web_agent.shared.message_privacy import without_reasoning, without_unparsed_tool_calls
from web_agent.domain.history import _reference as history_reference
from web_agent.storage.trace import TraceStore
from web_agent.storage.active_run import SESSION_ENV, publish_active, finish_active


_active = ContextVar("web_agent_observation", default=None)
log = logging.getLogger(__name__)


def note_terminal_commit(thread_id, next_node):
    span = _active.get()
    if span is None or next_node is not None or span.thread_id != thread_id:
        return
    try:
        finish_active(span.recorder.events.database_path.parent, span.recorder.session_id,
                      thread_id=thread_id, run_id=span.run_id)
    except Exception as exc:
        span.recorder.failed_observation(exc)


@dataclass
class Span:
    recorder: object
    thread_id: str
    run_id: str
    node_execution_id: str
    sources: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    ordered_sources: list = field(default_factory=list)


def _key(message):
    cleaned = without_reasoning(without_unparsed_tool_calls(message))
    return hashlib.sha256(json.dumps(message_to_dict(cleaned), ensure_ascii=False,
                                    sort_keys=True, default=str).encode()).hexdigest()


def _reference(message):
    values = message.additional_kwargs
    result = {}
    if "history_reference" in values:
        result["history_reference"] = history_reference(values["history_reference"]).to_dict()
    if "history_sources" in values:
        result["history_sources"] = [history_reference(value).to_dict() for value in values["history_sources"]]
    return result


def note_preflight(measurement, budget, stage):
    span = _active.get()
    if span is None:
        return
    try:
        data = {"kind": "request_preflight", "stage": stage, "estimated_input": measurement.tokens,
                "guard_tokens": measurement.guard_tokens, "input_budget": budget,
                "count_method": measurement.method, "passed": measurement.guard_tokens <= budget}
        span.steps.append(data)
        span.recorder.emit(span, "request_preflight", data)
    except Exception as exc:
        span.recorder.failed_observation(exc)


def note_window(before, after, control):
    span = _active.get()
    if span is None:
        return
    try:
        old = {message.id: _key(message) for message in before}
        new = {message.id: _key(message) for message in after}
        span.recorder.emit(span, "context_window_prepared", {
            "removed_ids": [key for key in old if key not in new],
            "retained_ids": [key for key in old if key in new],
            "replaced_ids": [key for key in new if key in old and old[key] != new[key]],
            "added_ids": [key for key in new if key not in old],
            "reason": "context_boundary_preparation", "commit_state": "see_checkpoint",
            "estimated_input": control["estimated_input"], "guard_tokens": control["input_guard_tokens"],
            "input_budget": control["input_budget"], "stopped": control["stop_reason"] is not None,
        })
    except Exception as exc:
        span.recorder.failed_observation(exc)


def note_context(state, messages):
    span = _active.get()
    if span is None:
        return
    try:
        original = {_key(message): index for index, message in enumerate(state.get("messages", []))}
        ordered = []
        for index, message in enumerate(messages[:512]):
            key = _key(message)
            origin = original.get(key)
            if index == 0:
                source = "system_prefix"
            elif index == 1:
                source = "task_prefix"
            elif origin is not None:
                source = "active_window"
            elif message.type == "system":
                source = "summary"
            else:
                source = "branch_handoff"
            if message.additional_kwargs.get("rag_kind"):
                source = "knowledge"
            span.sources[key] = {"source": source, "source_message_id": message.id,
                                 "source_index": origin, "reason": "context_builder",
                                 "references": _reference(message)}
            ordered.append((key, dict(span.sources[key])))
        span.ordered_sources = ordered
        span.steps.append({"kind": "context_build", "input_count": len(state.get("messages", [])),
                           "output_count": len(messages)})
    except Exception as exc:
        span.recorder.failed_observation(exc)


def note_projection(before, after):
    span = _active.get()
    if span is None:
        return
    try:
        ordered = []
        for index, (original, projected) in enumerate(zip(before[:512], after[:512])):
            previous = span.ordered_sources[index] if index < len(span.ordered_sources) else None
            source = dict(previous[1] if previous and previous[0] == _key(original) else
                          span.sources.get(_key(original), {"source": "caller", "reason": "caller_supplied"}))
            source["transform"] = "role_projection" if original.type != projected.type else "protocol_projection"
            span.sources[_key(projected)] = source
            ordered.append((_key(projected), dict(source)))
        span.ordered_sources = ordered
        span.steps.append({"kind": "request_projection", "input_count": len(before), "output_count": len(after)})
    except Exception as exc:
        span.recorder.failed_observation(exc)


def link_model(record, messages, *, role, stage):
    span = _active.get()
    if span is None:
        return
    try:
        rows = []
        for index, message in enumerate(messages[:512]):
            previous = span.ordered_sources[index] if index < len(span.ordered_sources) else None
            source = dict(previous[1] if previous and previous[0] == _key(message) else span.sources.get(_key(message), {
                "source": "caller", "reason": "caller_supplied", "source_message_id": message.id,
                "references": _reference(message),
            }))
            rows.append({"index": index, "role": message.type, **source})
        span.recorder.emit(span, "model_link", {
            "started_event_id": record.started.event_id, "role": role, "stage": stage,
            "messages": rows, "message_count": len(messages), "steps": span.steps[-12:],
            "coverage": "partial" if len(messages) > 512 or any(row["source"] == "caller" for row in rows) else "captured",
        }, call_id=record.call_id)
    except Exception as exc:
        span.recorder.failed_observation(exc)


@contextmanager
def tool_observation(call, *, reused=False):
    span = _active.get()
    clock = time.perf_counter()
    if span:
        span.recorder.emit(span, "tool_reused" if reused else "tool_started",
                           {"tool_name": call["name"]}, tool_call_id=call["id"])
    try:
        yield
    except BaseException as exc:
        if span:
            span.recorder.emit(span, "tool_failed", {"error_type": type(exc).__name__, "tool_name": call["name"]},
                               tool_call_id=call["id"])
        raise
    else:
        if span and not reused:
            span.recorder.emit(span, "tool_returned", {"tool_name": call["name"],
                "elapsed_ms": (time.perf_counter() - clock) * 1000}, tool_call_id=call["id"])


class TraceRecorder:
    def __init__(self, events, *, store=None):
        self.events = events
        self.store = store if store is not None else TraceStore(events.database_path.parent / "trace.sqlite3")
        self.run_id = uuid.uuid4().hex
        self.started = set()
        self.dropped = 0
        self.graph = {}
        self.session_id = os.environ.get(SESSION_ENV)

    def failed_observation(self, exc):
        self.dropped += 1
        log.warning("observation incomplete: error_type=%s dropped=%s", type(exc).__name__, self.dropped)
        try:
            path = self.events.database_path.parent / "trace-health.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"version": 1, "run_id": self.run_id, "dropped": self.dropped,
                                             "error_type": type(exc).__name__}), encoding="utf-8")
            temporary.replace(path)
        except Exception:
            pass

    def emit(self, span, kind, data, **links):
        try:
            self.store.append(thread_id=span.thread_id, run_id=span.run_id,
                              node_execution_id=span.node_execution_id, kind=kind,
                              data={**data, "dropped_records": self.dropped}, **links)
        except Exception as exc:
            self.failed_observation(exc)

    def wrap(self, name, runnable):
        def invoke(state, config):
            configurable = config.get("configurable")
            thread_id = configurable.get("thread_id") if isinstance(configurable, Mapping) else None
            if not thread_id:
                return runnable.invoke(state, config)
            span = Span(self, thread_id, self.run_id, uuid.uuid4().hex)
            token = _active.set(span)
            clock = time.perf_counter()
            if thread_id not in self.started:
                self.started.add(thread_id)
                try:
                    publish_active(self.events.database_path.parent, self.session_id, thread_id, self.run_id)
                except Exception as exc:
                    self.failed_observation(exc)
                self.emit(span, "run_started", {"graph": self.graph})
            metadata = state if isinstance(state, Mapping) else {}
            self.emit(span, "node_started", {"node": name, "epoch": metadata.get("epoch"),
                                            "tier": metadata.get("tier")})
            try:
                result = runnable.invoke(state, config)
            except BaseException as exc:
                self.emit(span, "node_failed", {"node": name, "error_type": type(exc).__name__,
                                               "elapsed_ms": (time.perf_counter() - clock) * 1000})
                raise
            else:
                self.emit(span, "node_finished", {"node": name, "elapsed_ms": (time.perf_counter() - clock) * 1000})
                return result
            finally:
                _active.reset(token)
        return RunnableLambda(invoke)


def attach_trace(builder, recorder):
    try:
        edges = set(builder.edges)
        for source, branches in builder.branches.items():
            for branch in branches.values():
                if isinstance(branch.ends, dict):
                    edges.update((source, target) for target in branch.ends.values())
        recorder.graph = {"nodes": list(builder.nodes), "edges": sorted([list(edge) for edge in edges])}
        replacements = {name: replace(spec, runnable=recorder.wrap(name, spec.runnable))
                        for name, spec in builder.nodes.items()}
    except Exception as exc:
        recorder.failed_observation(exc)
        return
    builder.nodes.update(replacements)
