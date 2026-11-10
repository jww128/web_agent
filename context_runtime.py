"""调用前预算、同步压缩与可恢复停止；不调用业务工具。"""
from __future__ import annotations

import json
import hashlib
import math
import os
from dataclasses import asdict, dataclass
from typing import Annotated, Mapping

from langchain_core.messages import AIMessage, ToolMessage, message_to_dict
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph.message import add_messages

from web_agent._context_compression import _ContextCompressor
from web_agent._history_archive import _HistoryReference
from web_agent._history_codec import _HistoryMessageCodec
from web_agent.context import _plan_message_partition
from web_agent.input_count import COUNT_METHOD
from web_agent.node_wrappers import _get_thread_id
from web_agent.node_persistence import NodePersistence, fixed_next_node


@dataclass(frozen=True, slots=True)
class ContextSettings:
    window: int
    output_reserve: int
    trigger_ratio: float = 0.8
    retry_messages: int = 12

    def __post_init__(self):
        if type(self.window) is not int or type(self.output_reserve) is not int:
            raise ValueError("上下文窗口和输出预留量必须为整数")
        if not 0 < self.output_reserve < self.window:
            raise ValueError("输出预留量必须大于 0 且小于上下文窗口")
        if not isinstance(self.trigger_ratio, (int, float)) or isinstance(self.trigger_ratio, bool) or not 0 < self.trigger_ratio < 1:
            raise ValueError("压缩触发比例必须在 0 与 1 之间")
        if type(self.retry_messages) is not int or self.retry_messages < 1:
            raise ValueError("压缩重试消息间隔必须为正整数")

    @property
    def input_budget(self):
        return self.window - self.output_reserve

    @classmethod
    def from_environment(cls, values: Mapping[str, str] | None = None):
        values = os.environ if values is None else values
        try:
            return cls(
                window=int(values["CONTEXT_WINDOW"]),
                output_reserve=int(values["CONTEXT_OUTPUT_RESERVE"]),
                trigger_ratio=float(values.get("CONTEXT_TRIGGER_RATIO", "0.8")),
                retry_messages=int(values.get("COMPRESSION_RETRY_MESSAGES", "12")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "上下文配置无效：请配置 CONTEXT_WINDOW、CONTEXT_OUTPUT_RESERVE，"
                "并检查 CONTEXT_TRIGGER_RATIO、COMPRESSION_RETRY_MESSAGES"
            ) from exc


def estimate_input(messages, tools=(), extra=None):
    """按 UTF-8 字节保守估算文本输入，同时计入消息及工具协议开销。

    不是提供商 tokenizer 的精确计数；不依赖上一次请求的滞后用量。
    这里不截断内容，也不把本地 artifact 当作模型输入。
    """
    wire = []
    for message in messages:
        data = message_to_dict(message)["data"]
        wire.append({k: data[k] for k in (
            "content", "name", "tool_call_id", "tool_calls", "additional_kwargs",
        ) if k in data and data[k]})
    schemas = [convert_to_openai_tool(t) for t in tools]
    raw = json.dumps([wire, schemas, extra], ensure_ascii=False, sort_keys=True)
    return len(raw.encode("utf-8")) + 32 * len(messages) + 64


@dataclass(frozen=True, slots=True)
class InputCount:
    tokens: int
    guard_tokens: int
    method: str
    fallback_reason: str | None = None


def count_for_window(messages, tools=(), extra=None, *, counter=None) -> InputCount:
    reason = "counter_unavailable"
    if counter is not None:
        try:
            tokens = counter(messages)
            if type(tokens) is not int or tokens <= 0:
                raise ValueError("无效的 token 计数")
            # 回放的最大低估为 56 token。固定余量覆盖协议差异，比例余量覆盖长文本。
            return InputCount(tokens, math.ceil(tokens * 1.02) + 128, COUNT_METHOD)
        except (OSError, ImportError, ValueError, TypeError, RuntimeError, AssertionError, KeyError, NotImplementedError) as exc:
            reason = type(exc).__name__
    tokens = estimate_input(messages, tools, extra)
    return InputCount(tokens, tokens, "utf8-bytes", reason)


def make_history_tool(events):
    codec = _HistoryMessageCodec(events)

    @tool
    def read_history(
        archive_event_id: str, message_id: str,
        config: RunnableConfig,
        tool_call_id: Annotated[str, InjectedToolCallId],
        cursor: Annotated[str | None, "翻页时原样传入上一页返回的 next_cursor"] = None,
    ) -> ToolMessage:
        """按程序提供的引用读取历史消息或摘要。

        原样传入「历史摘要引用」或回查视图里的 archive_event_id 和 message_id。
        模型思路、调用请求和工具结果依序分页。直接给出工具结果引用可跳读。
        如果返回 next_cursor，保持原来的两个引用参数并传入该游标。
        """
        # Python 语法：Annotated 隐藏注入参数，模型只填写两个引用字段。
        ref = _HistoryReference(archive_event_id=archive_event_id, message_id=message_id)
        return codec.prepare_page(thread_id=_get_thread_id(config), reference=ref,
                                  cursor=cursor, tool_call_id=tool_call_id)

    return read_history


class ContextBudgetExceeded(RuntimeError):
    """快照已经保存；停止调用模型，由终端报告原因。"""


class ContextBoundary:
    def __init__(self, *, settings: ContextSettings, persistence: NodePersistence, summarizer, request_builder, tools, stage, extra=None, counter=None):
        self.settings = settings
        self.persistence = persistence
        self.compressor = _ContextCompressor(persistence.checkpoint_store.event_store, summarizer)
        self.request_builder = request_builder
        self.tools = tools
        self.stage = stage
        self.extra = extra
        self.counter = counter
        self.node_name = f"context_{stage}"
        # 配置变化是新的检查操作，不能与旧预算下的停止快照争用同一个幂等键。
        policy = json.dumps(
            {**asdict(settings), "input_count_policy": "v2", "local_counter": counter is not None},
            sort_keys=True, separators=(",", ":"),
        )
        self.commit_name = self.node_name + ":policy-" + hashlib.sha256(policy.encode("utf-8")).hexdigest()

    def estimate(self, state):
        return count_for_window(self.request_builder(state), self.tools, self.extra, counter=self.counter)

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
        measurement = self.estimate(state)
        update = {}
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
        update["context_control"] = control
        normalized = self.persistence.commit(
            thread_id=_get_thread_id(config), node_name=self.commit_name,
            state_before=state, update=update,
            next_node_resolver=fixed_next_node(self.node_name if control["stop_reason"] else self.stage),
        )
        if control["stop_reason"]:
            raise ContextBudgetExceeded(f"{control['stop_reason']}。当前快照已保存，运行停止。")
        return normalized

    def check_actual_request(self, state, config, messages):
        """最后一道检查覆盖调用前动态附加的资料；不会再次调用压缩器。"""
        measurement = count_for_window(messages, self.tools, self.extra, counter=self.counter)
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
