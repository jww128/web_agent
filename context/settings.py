"""Explicit context configuration, independent of runtime construction."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

@dataclass(frozen=True, slots=True)
class ContextSettings:
    window: int
    output_reserve: int
    trigger_ratio: float = 0.8
    retry_messages: int = 12
    summary_input_limit: int = 16384
    summary_output_limit: int = 2048

    def __post_init__(self):
        if type(self.window) is not int or type(self.output_reserve) is not int:
            raise ValueError("上下文窗口和输出预留量必须为整数")
        if not 0 < self.output_reserve < self.window:
            raise ValueError("输出预留量必须大于 0 且小于上下文窗口")
        if not isinstance(self.trigger_ratio, (int, float)) or isinstance(self.trigger_ratio, bool) or not 0 < self.trigger_ratio < 1:
            raise ValueError("压缩触发比例必须在 0 与 1 之间")
        if type(self.retry_messages) is not int or self.retry_messages < 1:
            raise ValueError("压缩重试消息间隔必须为正整数")
        if any(type(value) is not int or value < 1 for value in
               (self.summary_input_limit, self.summary_output_limit)):
            raise ValueError("副模型输入和输出上限必须为正整数")
        from web_agent.context.summary_batches import FLASH_CONTEXT, FLASH_OUTPUT
        if self.summary_output_limit > FLASH_OUTPUT or self.summary_input_limit + self.summary_output_limit > FLASH_CONTEXT:
            raise ValueError("副模型默认预算超过 Flash 服务端限制")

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
                summary_input_limit=int(values.get("SUMMARY_MAX_INPUT_TOKENS", "16384")),
                summary_output_limit=int(values.get("SUMMARY_MAX_OUTPUT_TOKENS", "2048")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "上下文配置无效：请配置 CONTEXT_WINDOW、CONTEXT_OUTPUT_RESERVE，"
                "并检查 CONTEXT_TRIGGER_RATIO、COMPRESSION_RETRY_MESSAGES 和 SUMMARY_MAX_*_TOKENS"
            ) from exc
