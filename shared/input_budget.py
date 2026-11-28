"""Pure request counting with an injected counter and a conservative fallback."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from langchain_core.messages import message_to_dict
from langchain_core.utils.function_calling import convert_to_openai_tool

COUNT_METHOD = "deepseek-v41-text"

def _estimate_serialized_input(value: object, message_count: int) -> int:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return len(raw.encode("utf-8")) + 32 * message_count + 64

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
    return _estimate_serialized_input([wire, schemas, extra], len(messages))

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
