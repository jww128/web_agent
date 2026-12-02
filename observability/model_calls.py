"""Model-call event projection, hashes and filtered message persistence.

The execution lifecycle is owned by models.gateway. This module publishes the
same started/finished records and never invokes a model itself.
"""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal
from langchain_core.messages import AIMessage, message_to_dict
import hashlib
import json
import logging
import uuid
from web_agent.models.budget import ApiBudget
from web_agent.shared.message_privacy import without_reasoning, without_unparsed_tool_calls
from web_agent.storage.events import EventRecord, EventStore, EventType
from web_agent.storage.history.codec import _HistoryMessageCodec


@dataclass(frozen=True)
class StartedCall:
    call_id: str
    thread_id: str
    started: EventRecord
    estimate: int
    reserved: dict | None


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


class ModelCallRecorder:
    def __init__(self, events: EventStore):
        self.events = events
        self.codec = _HistoryMessageCodec(events)


    def start(self, *, messages, thread_id, role, stage, epoch,
               summary_ref=None, model_name=None, max_output=None, tools=(), extra=None,
               prefix_length=2, budget: ApiBudget | None = None, estimated_input=None,
               input_count_method=None):
        from web_agent.shared.input_budget import estimate_input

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

        return StartedCall(call_id, thread_id, started, estimate, reserved)


    def failed(self, record, exc, *, elapsed_ms):
        call_id, thread_id, started, estimate, reserved = record.call_id, record.thread_id, record.started, record.estimate, record.reserved
        try:
            self.events.append(
                thread_id=thread_id, event_type=EventType.MODEL_CALL_FINISHED,
                dedupe_key=f"model-finish:{call_id}", content={
                    "schema_version": 1, "call_id": call_id, "started_event_id": started.event_id,
                    "status": "cancelled" if not isinstance(exc, Exception) else "failed",
                    "error_type": type(exc).__name__, "elapsed_ms": elapsed_ms,
                    "usage": None, "response_ref": None,
                    "charged_upper_cny": reserved["reserved_cny"] if reserved else None,
                },
            )
        except Exception:
            # 记录失败不能掩盖原来的停止信号；started 已保留全额预算占用。
            logging.getLogger(__name__).warning("model finish record unavailable: call_id=%s", call_id)


    def succeeded(self, record, response, *, elapsed_ms, budget=None):
        call_id, thread_id, started, estimate, reserved = record.call_id, record.thread_id, record.started, record.estimate, record.reserved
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
                "status": "succeeded", "elapsed_ms": elapsed_ms, "response_ref": response_ref,
                "usage": usage, "model_returned": response.response_metadata.get("model_name"),
                "input_estimate_error": estimate - usage["input_tokens"] if usage["input_tokens"] is not None else None,
                "estimate_to_actual_ratio": estimate / usage["input_tokens"] if usage["input_tokens"] else None,
                "finish_reason": response.response_metadata.get("finish_reason"),
                **({"invalid_tool_call_count": invalid_call_count} if invalid_call_count else {}),
                "charged_upper_cny": str(charged) if charged is not None else None,
            },
        )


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
