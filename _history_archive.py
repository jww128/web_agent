"""内部历史归档；尚未接入运行窗口或模型查询工具。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
)

from web_agent.context import KEEP, _plan_message_partition
from web_agent.context_snapshot import ContextSnapshotStore
from web_agent.event_store import EventRecord, EventStore, EventType


_REFERENCE_TAG = "history_reference"
_SOURCES_TAG = "history_sources"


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


def _reference_stub(message: BaseMessage, reference: _HistoryReference) -> BaseMessage:
    """显式构造轻量消息，防止正文通过 artifact 或其他附加字段再次写入。"""
    common = {
        "id": message.id,
        "name": message.name,
        "content": "",
        "additional_kwargs": {_REFERENCE_TAG: reference.to_dict()},
    }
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


class _HistoryArchiveStore:
    """内部接口：归档一个窗口，以及按归档记录读取消息原文。

    source_context_ref 固定本次完整窗口版本，archive_key 表示逻辑操作身份。
    相同键的相同操作复用旧事件；不同内容继续由 EventStore 拒绝覆盖。
    所有写入均先准备 Blob，最后发布归档事件。失败不改动 State 或 Checkpoint。
    """

    def __init__(self, event_store: EventStore) -> None:
        self.events = event_store
        self.snapshots = ContextSnapshotStore(event_store.blob_store)

    def archive(
        self,
        *,
        thread_id: str,
        archive_key: str,
        messages: Sequence[BaseMessage],
        keep_recent: int = KEEP,
    ) -> EventRecord | None:
        _text(thread_id, "thread_id")
        _text(archive_key, "archive_key")
        plan = _plan_message_partition(messages, keep_recent=keep_recent)
        if not plan.archive_ids:
            return None

        cache: dict[str, dict[str, Any]] = {}
        prepared: list[BaseMessage] = []
        for index, message in enumerate(messages):
            copied = message.model_copy(deep=True)
            metadata = copied.additional_kwargs
            if _REFERENCE_TAG in metadata:
                if index < 2:
                    raise ValueError("fixed prefix cannot be a history reference")
                if _SOURCES_TAG in metadata:
                    raise ValueError("reference payload cannot also declare sources")
                canonical, _ = self._resolve(
                    thread_id, _reference(metadata[_REFERENCE_TAG]), cache
                )
                copied = _reference_stub(copied, canonical)
            elif _SOURCES_TAG in metadata:
                canonical_sources = []
                for source in _sources(metadata[_SOURCES_TAG]):
                    canonical, _ = self._resolve(thread_id, source, cache)
                    if canonical not in canonical_sources:
                        canonical_sources.append(canonical)
                metadata[_SOURCES_TAG] = [ref.to_dict() for ref in canonical_sources]
            prepared.append(copied)

        source_context_ref = self.snapshots.save(messages=prepared)
        # 从保存后的版本重新规划，不接收可能已经过期的外部候选清单。
        window = self.snapshots.load_with_refs(content_ref=source_context_ref)
        plan = _plan_message_partition(
            [message for message, _ in window], keep_recent=keep_recent
        )
        by_id = {message.id: (message, ref) for message, ref in window}
        entries = []
        for message_id in plan.archive_ids:
            message, body_ref = by_id[message_id]
            if _REFERENCE_TAG in message.additional_kwargs:
                canonical, body_ref = self._resolve(
                    thread_id, _reference(message.additional_kwargs[_REFERENCE_TAG]), cache
                )
                entries.append({
                    "message_id": message_id,
                    "kind": "reference",
                    "body_ref": body_ref,
                    "origin": canonical.to_dict(),
                })
            else:
                entries.append({
                    "message_id": message_id,
                    "kind": "original",
                    "body_ref": body_ref,
                    "sources": message.additional_kwargs.get(_SOURCES_TAG, []),
                })

        return self.events.append(
            thread_id=thread_id,
            event_type=EventType.MESSAGE_ARCHIVE,
            dedupe_key=f"message-archive:{archive_key}",
            content={
                "schema_version": 1,
                "source_context_ref": source_context_ref,
                "keep_recent": keep_recent,
                "prefix_ids": list(plan.prefix_ids),
                "recent_ids": list(plan.recent_ids),
                "entries": entries,
            },
        )

    def read(
        self, *, thread_id: str, archive_event_id: str, message_id: str
    ) -> _HistoryRecall:
        _text(thread_id, "thread_id")
        ref, body_ref = self._resolve(
            thread_id,
            _HistoryReference(
                _text(archive_event_id, "archive_event_id"),
                _text(message_id, "message_id"),
            ),
            {},
        )
        # 原文已经是 ContextSnapshotStore 的单条消息 Blob；无需再次写入。
        payload = json.loads(self.events.blob_store.get_text(body_ref))
        if not isinstance(payload, dict):
            raise ValueError("invalid archived message payload")
        message = messages_from_dict([payload])[0]
        if message.id != ref.message_id:
            raise ValueError("archived message identity does not match its origin")
        return _HistoryRecall(message=message, reference=ref)

    def _resolve(
        self,
        thread_id: str,
        reference: _HistoryReference,
        cache: dict[str, dict[str, Any]],
    ) -> tuple[_HistoryReference, str]:
        record = self._load(thread_id, reference.archive_event_id, cache)
        entry = next(
            (entry for entry in record["entries"] if entry["message_id"] == reference.message_id),
            None,
        )
        if entry is None:
            raise LookupError("message is not in the archive")
        if entry["kind"] == "original":
            return reference, entry["body_ref"]

        origin = _reference(entry["origin"])
        original = self._load(thread_id, origin.archive_event_id, cache)
        target = next(
            (item for item in original["entries"] if item["message_id"] == origin.message_id),
            None,
        )
        if target is None or target["kind"] != "original":
            raise ValueError("history reference must point directly to an original entry")
        if entry["body_ref"] != target["body_ref"]:
            raise ValueError("history reference points to a different message version")
        return origin, target["body_ref"]

    def _load(
        self, thread_id: str, event_id: str, cache: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        if event_id in cache:
            return cache[event_id]
        event = self.events.get_event(event_id)
        if event is None:
            raise LookupError("archive event does not exist")
        if event.thread_id != thread_id:
            raise ValueError("archive belongs to a different thread")
        if event.event_type != EventType.MESSAGE_ARCHIVE:
            raise ValueError("event is not a message archive")
        payload = self.events.load_content(event)
        if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
            raise ValueError("invalid archive schema")
        if payload["schema_version"] != 1:
            raise ValueError("unsupported archive schema")
        source = _text(payload.get("source_context_ref"), "source_context_ref")
        window = self.snapshots.load_with_refs(content_ref=source)
        for index, (message, _) in enumerate(window):
            metadata = message.additional_kwargs
            if _REFERENCE_TAG in metadata:
                origin = _reference(metadata[_REFERENCE_TAG])
                if (
                    index < 2
                    or _SOURCES_TAG in metadata
                    or message_to_dict(message) != message_to_dict(_reference_stub(message, origin))
                ):
                    raise ValueError("invalid persisted history reference")
            elif _SOURCES_TAG in metadata:
                _sources(metadata[_SOURCES_TAG])
        plan = _plan_message_partition(
            [message for message, _ in window], keep_recent=payload.get("keep_recent")
        )
        entries = payload.get("entries")
        if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
            raise ValueError("invalid archive entries")
        if (
            payload.get("prefix_ids") != list(plan.prefix_ids)
            or payload.get("recent_ids") != list(plan.recent_ids)
            or [item.get("message_id") for item in entries] != list(plan.archive_ids)
        ):
            raise ValueError("archive partition does not match its source window")
        by_id = {message.id: (message, ref) for message, ref in window}
        for entry in entries:
            message, source_ref = by_id[entry["message_id"]]
            _text(entry.get("body_ref"), "body_ref")
            metadata = message.additional_kwargs
            if _REFERENCE_TAG in metadata:
                origin = _reference(metadata[_REFERENCE_TAG])
                if (
                    set(entry) != {"message_id", "kind", "body_ref", "origin"}
                    or entry.get("kind") != "reference"
                    or entry.get("origin") != origin.to_dict()
                    or "sources" in entry
                ):
                    raise ValueError("invalid persisted history reference")
            else:
                if (
                    set(entry) != {"message_id", "kind", "body_ref", "sources"}
                    or entry.get("kind") != "original"
                    or entry["body_ref"] != source_ref
                    or "origin" in entry
                    or entry.get("sources") != metadata.get(_SOURCES_TAG, [])
                ):
                    raise ValueError("original entry does not match its source version")
                _sources(entry["sources"])
        cache[event_id] = payload
        return payload
