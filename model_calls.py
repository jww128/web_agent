"""主副模型逐次调用观测；可选的单任务、串行人民币验收预算。

调用前发布 started，调用后发布 finished。没有 finished 的请求仍占用全额预留，
因此中断、网络错误及恢复不会把已经发起的请求误当成免费。
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal

from langchain_core.messages import AIMessage, BaseMessage, message_to_dict
from web_agent.message_privacy import without_reasoning, without_unparsed_tool_calls

from web_agent._history_codec import _HistoryMessageCodec
from web_agent.event_store import EventStore, EventType


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode("utf-8")).hexdigest()


def _number(*values):
    return next((v for v in values if type(v) is int and v >= 0), None)


def normalize_usage(response):
    """缺失与零不同；提供商原始缓存字段优先于 SDK 标准化缓存字段。"""
    usage = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    raw = metadata.get("token_usage") or metadata.get("usage") or {}
    inputs = usage.get("input_token_details") or {}
    outputs = usage.get("output_token_details") or {}
    raw_inputs = raw.get("prompt_tokens_details") or {}
    raw_outputs = raw.get("completion_tokens_details") or {}
    result = {
        "input_tokens": _number(usage.get("input_tokens"), raw.get("prompt_tokens")),
        "output_tokens": _number(usage.get("output_tokens"), raw.get("completion_tokens")),
        "cache_read": _number(raw.get("prompt_cache_hit_tokens"), inputs.get("cache_read"), raw_inputs.get("cached_tokens")),
        "cache_creation": _number(inputs.get("cache_creation"), raw.get("cache_creation_input_tokens")),
        "reasoning_tokens": _number(outputs.get("reasoning"), raw_outputs.get("reasoning_tokens")),
    }
    if result["input_tokens"] is not None and result["cache_read"] is not None:
        if result["cache_read"] > result["input_tokens"]:
            result["cache_read"] = None
    result["cache_hit_rate"] = (
        result["cache_read"] / result["input_tokens"]
        if result["input_tokens"] and result["cache_read"] is not None else None
    )
    return result


class ApiBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FlashPeakPrices:
    """2026-11-06 官方人民币峰价，单位：元/百万 token。

    https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
    使用峰价得出费用上界，不冒充账户实际账单。
    """
    input_miss: Decimal = Decimal("2")
    input_hit: Decimal = Decimal("0.04")
    output: Decimal = Decimal("8")

    def cost(self, inputs, outputs, hits=0):
        return (Decimal(inputs - hits) * self.input_miss + Decimal(hits) * self.input_hit + Decimal(outputs) * self.output) / Decimal(1000000)


class ApiBudget:
    def __init__(self, events: EventStore, thread_id: str, *, limit_cny="9", max_calls=30,
                 scope=None, scope_limit_cny=None, scope_max_calls=None):
        self.events, self.thread_id = events, thread_id
        self.limit = Decimal(limit_cny)
        if not self.limit.is_finite() or not 0 < self.limit <= 9:
            raise ValueError("验收预算阈值必须在 0 与 9 元之间")
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("max_calls must be positive")
        self.max_calls = max_calls
        self.scope = scope
        self.scope_limit = None
        self.scope_max_calls = scope_max_calls
        if scope is not None:
            if not isinstance(scope, str) or not scope or scope_limit_cny is None:
                raise ValueError("验收子预算需要名称和费用上限")
            self.scope_limit = Decimal(scope_limit_cny)
            if not self.scope_limit.is_finite() or not 0 < self.scope_limit <= self.limit:
                raise ValueError("验收子预算应大于零且不超过总阈值")
            if type(scope_max_calls) is not int or not 0 < scope_max_calls <= max_calls:
                raise ValueError("验收子预算的调用次数上限无效")
        elif scope_limit_cny is not None or scope_max_calls is not None:
            raise ValueError("验收子预算需要名称")
        self.prices = FlashPeakPrices()

    def ledger(self, *, scope=None, reserved_only=False):
        started, finished = {}, {}
        for event in self.events.iter_events(self.thread_id):
            if event.event_type == EventType.MODEL_CALL_STARTED:
                row = self.events.load_content(event)
                reservation = row.get("budget")
                if reservation is not None and (scope is None or reservation.get("scope") == scope):
                    started[row["call_id"]] = Decimal(reservation["reserved_cny"])
            elif event.event_type == EventType.MODEL_CALL_FINISHED and not reserved_only:
                row = self.events.load_content(event)
                if row.get("charged_upper_cny") is not None:
                    finished[row["call_id"]] = Decimal(row["charged_upper_cny"])
        spent = sum((finished.get(key, reserved) for key, reserved in started.items()), Decimal(0))
        return spent, len(started)

    def reserve(self, *, thread_id, model_name, estimated_input, max_output):
        if thread_id != self.thread_id or model_name != "deepseek-flash":
            raise ValueError("验收预算只适用于同一任务的 deepseek-flash 串行调用")
        if type(max_output) is not int or max_output < 1:
            raise ValueError("预算调用必须显式设置输出上限")
        if type(estimated_input) is not int or estimated_input < 0:
            raise ValueError("estimated_input must be non-negative")
        spent, count = self.ledger()
        reserved = self.prices.cost(estimated_input, max_output)
        if count >= self.max_calls or spent + reserved > self.limit:
            raise ApiBudgetExceeded(f"验收预算停止：已占用 {spent} 元，下一请求预留 {reserved} 元，阈值 {self.limit} 元，调用 {count}/{self.max_calls}")
        reservation = {"reserved_cny": str(reserved), "limit_cny": str(self.limit),
                       "pricing": "deepseek-flash-peak-cny-2026-11-06"}
        if self.scope is not None:
            committed, scoped_count = self.ledger(scope=self.scope, reserved_only=True)
            settled, _ = self.ledger(scope=self.scope)
            if scoped_count >= self.scope_max_calls or max(committed, settled) + reserved > self.scope_limit:
                raise ApiBudgetExceeded(f"验收子预算停止：{self.scope} 已预留 {committed} 元，调用 {scoped_count}/{self.scope_max_calls}")
            reservation["scope"] = self.scope
        return reservation

    def check_settled(self):
        if self.ledger()[0] > self.limit or (
            self.scope is not None and self.ledger(scope=self.scope)[0] > self.scope_limit
        ):
            raise ApiBudgetExceeded("接口实际用量超过费用阈值，记录已保存，停止验收")


class ModelCallRecorder:
    def __init__(self, events: EventStore):
        self.events = events
        self.codec = _HistoryMessageCodec(events)

    def invoke(self, *, call, messages, thread_id, role, stage, epoch,
               summary_ref=None, model_name=None, max_output=None, tools=(), extra=None,
               prefix_length=2, budget: ApiBudget | None = None, estimated_input=None,
               input_count_method=None):
        # 函数内导入避免 runtime → compressor → recorder 的模块依赖成环。
        from web_agent.context_runtime import estimate_input
        from langchain_core.utils.function_calling import convert_to_openai_tool

        conservative = estimate_input(messages, tools, extra) if estimated_input is None or budget is not None else None
        estimate = conservative if estimated_input is None else estimated_input
        reserved = None if budget is None else budget.reserve(
            thread_id=thread_id, model_name=model_name, estimated_input=max(estimate, conservative), max_output=max_output,
        )
        refs = []
        recorded = [without_reasoning(message) for message in messages]
        redacted = any(before is not after for before, after in zip(messages, recorded))
        for message in recorded:
            stored = self.codec.to_storage(thread_id=thread_id, message=message)
            ref, _ = self.events.blob_store.put_text(encode(message_to_dict(stored)))
            refs.append(ref)
        schemas = [convert_to_openai_tool(t) for t in tools]
        request_ref, _ = self.events.blob_store.put_text(encode({"message_refs": refs, "tools": schemas, "extra": extra}))
        call_id = uuid.uuid4().hex
        started = self.events.append(
            thread_id=thread_id, event_type=EventType.MODEL_CALL_STARTED,
            dedupe_key=f"model-start:{call_id}", content={
                "schema_version": 1, "call_id": call_id, "role": role, "stage": stage,
                "epoch": epoch, "summary_ref": summary_ref, "model_requested": model_name,
                "estimated_input": estimate, "max_output": max_output,
                "input_count_method": input_count_method or ("utf8-bytes" if estimated_input is None else "provided"),
                "fixed_prefix_hash": digest([message_to_dict(m) for m in recorded[:2]]),
                "stable_prefix_hash": digest([message_to_dict(m) for m in recorded[:prefix_length]]),
                "request_hash": digest({"messages": [message_to_dict(m) for m in recorded], "tools": schemas, "extra": extra}),
                **({"reasoning_redacted": True} if redacted else {}),
                "tools_hash": digest(schemas), "request_ref": request_ref, "budget": reserved,
            },
        )
        clock = time.perf_counter()
        try:
            response = call()
        except BaseException as exc:
            try:
                self.events.append(
                    thread_id=thread_id, event_type=EventType.MODEL_CALL_FINISHED,
                    dedupe_key=f"model-finish:{call_id}", content={
                        "schema_version": 1, "call_id": call_id, "started_event_id": started.event_id,
                        "status": "cancelled" if not isinstance(exc, Exception) else "failed",
                        "error_type": type(exc).__name__, "elapsed_ms": (time.perf_counter() - clock) * 1000,
                        "usage": None, "response_ref": None,
                        "charged_upper_cny": reserved["reserved_cny"] if reserved else None,
                    },
                )
            except Exception:
                # 记录失败不能掩盖原来的停止信号；started 已保留全额预算占用。
                logging.getLogger(__name__).warning("model finish record unavailable: call_id=%s", call_id)
            raise
        elapsed = (time.perf_counter() - clock) * 1000
        if not isinstance(response, BaseMessage):
            # 不将非标准对象通过 default=str 悄悄写入，started 的预算仍保留。
            raise TypeError("model response must be BaseMessage")
        invalid_call_count = len(response.invalid_tool_calls) if isinstance(response, AIMessage) else 0
        recorded_response = without_reasoning(without_unparsed_tool_calls(response))
        response_ref, _ = self.events.blob_store.put_text(encode(message_to_dict(recorded_response)))
        usage = normalize_usage(response)
        charged = None
        if budget is not None:
            if usage["input_tokens"] is not None and usage["output_tokens"] is not None:
                charged = budget.prices.cost(usage["input_tokens"], usage["output_tokens"], usage["cache_read"] or 0)
            else:
                charged = Decimal(reserved["reserved_cny"])
        self.events.append(
            thread_id=thread_id, event_type=EventType.MODEL_CALL_FINISHED,
            dedupe_key=f"model-finish:{call_id}", content={
                "schema_version": 1, "call_id": call_id, "started_event_id": started.event_id,
                "status": "succeeded", "elapsed_ms": elapsed, "response_ref": response_ref,
                "usage": usage, "model_returned": response.response_metadata.get("model_name"),
                "input_estimate_error": estimate - usage["input_tokens"] if usage["input_tokens"] is not None else None,
                "estimate_to_actual_ratio": estimate / usage["input_tokens"] if usage["input_tokens"] else None,
                "finish_reason": response.response_metadata.get("finish_reason"),
                **({"invalid_tool_call_count": invalid_call_count} if invalid_call_count else {}),
                "charged_upper_cny": str(charged) if charged is not None else None,
            },
        )
        if budget is not None:
            budget.check_settled()
        return response


def call_records(events, thread_id):
    """按开始顺序返回请求与结果；未完成、失败也保留在报告中。"""
    rows, ends = [], {}
    for event in events.iter_events(thread_id):
        if event.event_type == EventType.MODEL_CALL_STARTED:
            row = events.load_content(event)
            row["created_at"] = event.created_at
            rows.append(row)
        elif event.event_type == EventType.MODEL_CALL_FINISHED:
            row = events.load_content(event)
            ends[row["call_id"]] = row
    return [{**row, "result": ends.get(row["call_id"])} for row in rows]
