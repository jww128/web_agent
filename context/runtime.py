"""调用前预算、同步压缩与可恢复停止；不调用业务工具。"""
from __future__ import annotations

import json
import hashlib
import math
from dataclasses import asdict

from langchain_core.messages import AIMessage, ToolMessage, message_to_dict
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import RemoveMessage, add_messages

from web_agent.context.compression import _ContextCompressor
from web_agent.shared.message_groups import _plan_message_partition
from web_agent.storage.events import EventType
from web_agent.runtime.node_wrappers import _get_thread_id
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.shared.input_budget import count_for_window
from web_agent.context.settings import ContextSettings
from web_agent.context.errors import ContextBudgetExceeded
from web_agent.observability.trace import note_preflight, note_window


class ContextBoundary:
    def __init__(self, *, settings: ContextSettings, persistence: NodePersistence, summarizer,
                 request_builder, tools, stage, extra=None, counter=None, request_profile=None):
        self.settings = settings
        self.persistence = persistence
        self.events = persistence.checkpoint_store.event_store
        self.compressor = _ContextCompressor(
            self.events, summarizer, input_limit=settings.summary_input_limit,
            output_limit=settings.summary_output_limit,
        )
        self.request_builder = request_builder
        self.tools = tools
        self.stage = stage
        self.extra = extra
        self.counter = counter
        self.node_name = f"context_{stage}"
        # 配置变化是新的检查操作，不能与旧预算下的停止快照争用同一个幂等键。
        policy = {**asdict(settings), "input_count_policy": "v3", "local_counter": counter is not None}
        if request_profile is not None:
            policy["request_profile"] = request_profile
        policy = json.dumps(policy, sort_keys=True, separators=(",", ":"))
        self.commit_name = self.node_name + ":policy-" + hashlib.sha256(policy.encode("utf-8")).hexdigest()

    def estimate(self, state):
        return count_for_window(self.request_builder(state), self.tools, self.extra, counter=self.counter)

    def _emergency(self, thread_id, state, measurement, attempt):
        before = measurement.guard_tokens
        self.events.append(thread_id=thread_id, event_type=EventType.CONTEXT_COMPRESSION,
                           dedupe_key=attempt + ":start", content={
                               "mode": "emergency", "status": "started", "stage": self.stage,
                               "before_tokens": before, "input_budget": self.settings.input_budget,
                           })
        print(f"[紧急压缩] {self.stage} 上下文 {before}/{self.settings.input_budget} token，开始处理。", flush=True)
        result = self.compressor.prepare(thread_id=thread_id, state=state, keep_recent=4, emergency=True)
        update = result.as_update(state)
        replacements = ()
        reason = result.reason
        fallback_groups = 0
        covered = []
        if update:
            refs = dict(result.tool_references)
            replacements = tuple(
                message.model_copy(update={
                    "content": "[已归档工具结果，请按引用回查]\n" + json.dumps(refs[message.id].to_dict(), ensure_ascii=False),
                    "artifact": None, "additional_kwargs": {"archived_tool_reference": refs[message.id].to_dict()},
                })
                for message in state["messages"] if message.id in refs
            )
            candidate = {**state, **update, "messages": add_messages(
                state["messages"], [*update["messages"], *replacements],
            )}
            measurement = self.estimate(candidate)
            while measurement.guard_tokens > self.settings.input_budget and len(candidate["messages"]) > 2:
                head = candidate["messages"][2]
                width = 1 + (len(head.tool_calls) if isinstance(head, AIMessage) else 0)
                group = candidate["messages"][2:2 + width]
                update["messages"].extend(RemoveMessage(id=message.id) for message in group)
                candidate["messages"] = candidate["messages"][:2] + candidate["messages"][2 + width:]
                fallback_groups += 1
                measurement = self.estimate(candidate)
            covered = [message.id for message in candidate["messages"][2:]]
            replacements = tuple(message for message in replacements if message.id in covered)
            if measurement.guard_tokens > self.settings.input_budget:
                reason = "emergency_still_over_budget"
        succeeded = bool(update) and reason is None
        after = measurement.guard_tokens
        self.events.append(thread_id=thread_id, event_type=EventType.CONTEXT_COMPRESSION,
                           dedupe_key=attempt + ":finish", content={
                               "mode": "emergency", "status": "succeeded" if succeeded else "failed",
                               "stage": self.stage, "before_tokens": before, "after_tokens": after,
                               "input_budget": self.settings.input_budget, "reason": reason,
                               "fallback_groups": fallback_groups,
                           })
        outcome = "成功，主模型继续" if succeeded else f"失败，保存快照（{reason}）"
        print(f"[紧急压缩] {outcome}，{before} → {after} token。", flush=True)
        return (update, replacements, measurement, covered, None) if succeeded else ({}, (), None, [], reason)

    def invoke(self, state, config: RunnableConfig):
        messages = state["messages"]
        _plan_message_partition(messages)
        returned = set()
        for message in reversed(messages[2:]):
            if isinstance(message, ToolMessage):
                returned.add(message.tool_call_id)
                continue
            if isinstance(message, AIMessage) and message.tool_calls:
                if returned != {call["id"] for call in message.tool_calls}:
                    raise ValueError("需要先完整返回工具结果，再进入模型调用前节点")
            break
        old = state.get("context_control") or {}
        ids = [m.id for m in messages]
        tail = old.get("seen_tail")
        if tail is not None and tail not in ids:
            raise ValueError("无法定位上下文计数位置")
        count = old.get("observed_count", 0) + (len(ids) - ids.index(tail) - 1 if tail is not None else len(ids))
        failed_at = old.get("failed_at_count")
        control = {
            "seen_tail": ids[-1], "observed_count": count,
            "failed_at_count": failed_at, "failure_reason": old.get("failure_reason"),
            "stage": self.stage, "stop_reason": None,
        }
        for key in ("emergency_attempted", "compressed_recent_ids"):
            if key in old:
                control[key] = old[key]
        measurement = self.estimate(state)
        original_measurement = measurement
        update = {}
        replacements = ()
        eligible = failed_at is None or count - failed_at >= self.settings.retry_messages
        trigger = math.ceil(self.settings.input_budget * self.settings.trigger_ratio)
        if eligible and (measurement.tokens >= trigger or measurement.guard_tokens > self.settings.input_budget):
            result = self.compressor.prepare(thread_id=_get_thread_id(config), state=state)
            update = result.as_update(state)
            if result.status == "failed":
                control.update(failed_at_count=count, failure_reason=result.reason)
            elif result.status == "ready":
                control.update(failed_at_count=None, failure_reason=None)
        if update:
            candidate = {**state, **update}
            candidate["messages"] = add_messages(messages, update.get("messages", []))
            measurement = self.estimate(candidate)
        if measurement.guard_tokens > self.settings.input_budget:
            attempt = (
                f"emergency:{self.commit_name}:{state.get('epoch', 0)}:{ids[-1]}:{count}:"
                f"{measurement.guard_tokens}"
            )
            if old.get("emergency_attempted") != attempt:
                update, replacements, recovered, covered, reason = self._emergency(
                    _get_thread_id(config), state, measurement, attempt,
                )
                control["emergency_attempted"] = attempt
                if recovered is None:
                    measurement = original_measurement
                    control.update(failed_at_count=count, failure_reason=reason)
                else:
                    measurement = recovered
                    control.update(failed_at_count=None, failure_reason=None, compressed_recent_ids=covered)
            else:
                update = {}
                measurement = original_measurement
        final = messages
        if update:
            final = add_messages(messages, [*update.get("messages", []), *replacements])
            control["seen_tail"] = final[-1].id
            if "compressed_recent_ids" in control:
                remaining = {message.id for message in final}
                control["compressed_recent_ids"] = [
                    mid for mid in control["compressed_recent_ids"] if mid in remaining
                ]
        control["estimated_input"] = measurement.tokens
        control["input_guard_tokens"] = measurement.guard_tokens
        control["input_count_method"] = measurement.method
        control["input_count_fallback_reason"] = measurement.fallback_reason
        control["input_budget"] = self.settings.input_budget
        if measurement.guard_tokens > self.settings.input_budget:
            control["stop_reason"] = (
                f"上下文保护计数 {measurement.guard_tokens} 超过可用预算 {self.settings.input_budget}"
                + (f"；压缩失败：{control['failure_reason']}" if control["failure_reason"] else "")
            )
        note_window(messages, final, control)
        update["context_control"] = control
        normalized = self.persistence.commit(
            thread_id=_get_thread_id(config), node_name=self.commit_name,
            state_before=state, update=update,
            next_node_resolver=fixed_next_node(self.node_name if control["stop_reason"] else self.stage),
            window_replacements=replacements,
        )
        if control["stop_reason"]:
            raise ContextBudgetExceeded(f"{control['stop_reason']}。当前快照已保存，运行停止。")
        return normalized

    def check_actual_request(self, state, config, messages):
        """最后一道检查覆盖调用前动态附加的资料；不会再次调用压缩器。"""
        measurement = count_for_window(messages, self.tools, self.extra, counter=self.counter)
        note_preflight(measurement, self.settings.input_budget, self.stage)
        if measurement.guard_tokens <= self.settings.input_budget:
            return measurement
        reason = f"实际待发送上下文保护计数 {measurement.guard_tokens} 超过可用预算 {self.settings.input_budget}"
        control = {**state.get("context_control", {}), "stop_reason": reason,
                   "estimated_input": measurement.tokens, "input_guard_tokens": measurement.guard_tokens,
                   "input_count_method": measurement.method, "input_count_fallback_reason": measurement.fallback_reason,
                   "input_budget": self.settings.input_budget}
        self.persistence.commit(
            thread_id=_get_thread_id(config), node_name=f"{self.commit_name}_overflow",
            state_before=state, update={"context_control": control},
            next_node_resolver=fixed_next_node(self.node_name),
        )
        raise ContextBudgetExceeded(f"{reason}。当前快照已保存，运行停止。")
