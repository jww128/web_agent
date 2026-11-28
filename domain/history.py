"""Immutable history references and message projections, independent of storage."""
from __future__ import annotations

from dataclasses import dataclass
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

_REFERENCE_TAG = "history_reference"

_SOURCES_TAG = "history_sources"

_RAG_REFERENCE_ONLY_TAG = "rag_reference_only"

class _ArchiveOutsideRange(LookupError):
    pass

def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty str")
    return value

@dataclass(frozen=True, slots=True)
class _HistoryReference:
    """指向不可变归档中的一条消息版本，而非按消息 ID 查找最新内容。"""

    archive_event_id: str
    message_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "archive_event_id": self.archive_event_id,
            "message_id": self.message_id,
        }

def _reference(value: object) -> _HistoryReference:
    if not isinstance(value, dict) or set(value) != {"archive_event_id", "message_id"}:
        raise ValueError("invalid history reference")
    return _HistoryReference(
        archive_event_id=_text(value["archive_event_id"], "archive_event_id"),
        message_id=_text(value["message_id"], "message_id"),
    )

def _sources(value: object) -> list[_HistoryReference]:
    if not isinstance(value, list):
        raise ValueError("history sources must be a list")
    return [_reference(item) for item in value]

@dataclass(frozen=True, slots=True)
class _HistoryRecall:
    """原文与其规范引用；包装成当前消息由调用方负责。"""

    message: BaseMessage
    reference: _HistoryReference

    def as_reference(self, message: BaseMessage) -> BaseMessage:
        """标记原文召回载荷；保留内存内容，归档时只保存引用。"""
        if _SOURCES_TAG in message.additional_kwargs:
            raise ValueError("new analysis with sources cannot become a reference payload")
        copied = message.model_copy(deep=True)
        copied.additional_kwargs[_REFERENCE_TAG] = self.reference.to_dict()
        return copied

    def as_source(self, message: BaseMessage) -> BaseMessage:
        """为新的过程消息添加来源，正文仍然完整保存。"""
        if _REFERENCE_TAG in message.additional_kwargs:
            raise ValueError("reference payload cannot also be new analysis")
        copied = message.model_copy(deep=True)
        sources = _sources(copied.additional_kwargs.get(_SOURCES_TAG, []))
        if self.reference not in sources:
            sources.append(self.reference)
        copied.additional_kwargs[_SOURCES_TAG] = [source.to_dict() for source in sources]
        return copied

@dataclass(frozen=True, slots=True)
class _AvailableHistory:
    """运行读取结果；缺失以状态表达，严格归档校验仍由原有 read() 提供。"""

    reference: _HistoryReference
    message: BaseMessage | None
    sources: tuple[_HistoryReference, ...] = ()
    reason: str | None = None

def _reference_stub(message: BaseMessage, reference: _HistoryReference) -> BaseMessage:
    """显式构造轻量消息，防止正文通过 artifact 或其他附加字段再次写入。"""
    common = {
        "id": message.id,
        "name": message.name,
        "content": "",
        "additional_kwargs": {_REFERENCE_TAG: reference.to_dict()},
    }
    if _RAG_REFERENCE_ONLY_TAG in message.additional_kwargs:
        common["additional_kwargs"][_RAG_REFERENCE_ONLY_TAG] = [
            item.to_dict() for item in _sources(message.additional_kwargs[_RAG_REFERENCE_ONLY_TAG])
        ]
    if isinstance(message, ToolMessage):
        return ToolMessage(
            **common, tool_call_id=message.tool_call_id, status=message.status
        )
    if isinstance(message, AIMessage):
        if message.tool_calls or message.invalid_tool_calls:
            raise ValueError("reference payload cannot contain new tool calls")
        return AIMessage(**common)
    if isinstance(message, HumanMessage):
        return HumanMessage(**common)
    if isinstance(message, SystemMessage):
        return SystemMessage(**common)
    raise TypeError("unsupported history reference message")
