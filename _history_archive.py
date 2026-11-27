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

    def read_available(
        self, *, thread_id: str, reference: _HistoryReference, end_sequence: int | None = None,
    ) -> _AvailableHistory:
        """仅定位所选条目；不以无关消息正文是否可读作为前置条件。

        归档记录自身带有不可变正文引用。来源清单存在时核对位置绑定；清单
        缺失时仍尝试按归档中已发布的引用读正文，不猜测或选择其他版本。
        """
        canonical = reference
        sources: tuple[_HistoryReference, ...] = ()
        try:
            entry = self._locate_one(thread_id, reference, end_sequence=end_sequence)
            if entry["kind"] == "reference":
                canonical = _reference(entry["origin"])
                original = self._locate_one(thread_id, canonical, end_sequence=end_sequence)
                if original["kind"] != "original" or original["body_ref"] != entry["body_ref"]:
                    raise ValueError("history reference is not a canonical original version")
                entry = original
            sources = tuple(_sources(entry["sources"]))
            payload = json.loads(self.events.blob_store.get_text(entry["body_ref"]))
            if not isinstance(payload, dict):
                raise ValueError("invalid original message")
            message = messages_from_dict([payload])[0]
            if (
                message.id != canonical.message_id
                or _REFERENCE_TAG in message.additional_kwargs
                or _sources(message.additional_kwargs.get(_SOURCES_TAG, [])) != list(sources)
            ):
                raise ValueError("original message does not match its archive entry")
            return _AvailableHistory(canonical, message, sources)
        except _ArchiveOutsideRange:
            return _AvailableHistory(canonical, None, sources, "outside_committed_range")
        except (KeyError, ValueError, TypeError):
            return _AvailableHistory(canonical, None, sources, "invalid_record")
        except (LookupError, FileNotFoundError):
            return _AvailableHistory(canonical, None, sources, "not_found")
        except OSError:
            return _AvailableHistory(canonical, None, sources, "unreadable")

    def tool_group(
        self, thread_id: str, reference: _HistoryReference, message: AIMessage,
    ) -> list[_HistoryReference]:
        """Locate the immediate tool results using their occurrence IDs in this window."""
        self._locate_one(thread_id, reference)
        event = self.events.get_event(reference.archive_event_id)
        payload = self.events.load_content(event)
        entries = payload["entries"]
        index = next(i for i, entry in enumerate(entries) if entry["message_id"] == reference.message_id)
        manifest = json.loads(self.events.blob_store.get_text(payload["source_context_ref"]))
        calls = [call["id"] for call in message.tool_calls]
        first = index + 1
        end = first + len(calls)
        matched = {}
        for position in range(first, min(end, len(entries))):
            entry = entries[position]
            blob = manifest["message_refs"][len(payload["prefix_ids"]) + position]
            body = json.loads(self.events.blob_store.get_text(blob))
            result = messages_from_dict([body])[0]
            if not isinstance(result, ToolMessage) or result.id != entry["message_id"]:
                raise ValueError("invalid archived tool group")
            matched[result.tool_call_id] = _HistoryReference(reference.archive_event_id, result.id)
        if set(matched) != set(calls):
            raise ValueError("archived tool group is incomplete")
        return [matched[call] for call in calls]

    def _locate_one(
        self, thread_id: str, reference: _HistoryReference, *, end_sequence: int | None = None,
    ) -> dict[str, Any]:
        event = self.events.get_event(reference.archive_event_id)
        if event is None:
            raise LookupError("archive event does not exist")
        if event.thread_id != thread_id or event.event_type != EventType.MESSAGE_ARCHIVE:
            raise ValueError("archive identity does not match")
        if end_sequence is not None and event.sequence > end_sequence:
            raise _ArchiveOutsideRange("archive is outside the committed sequence range")
        payload = self.events.load_content(event)
        if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
            raise ValueError("invalid archive schema")
        if payload["schema_version"] != 1:
            raise ValueError("unsupported archive schema")
        entries = payload.get("entries")
        prefix, recent = payload.get("prefix_ids"), payload.get("recent_ids")
        keep = payload.get("keep_recent")
        if (
            not isinstance(entries, list)
            or not all(isinstance(item, dict) for item in entries)
            or not isinstance(prefix, list) or len(prefix) != 2
            or not isinstance(recent, list)
            or type(keep) is not int or keep < 0
        ):
            raise ValueError("invalid archive index")
        all_ids = [*prefix, *(item.get("message_id") for item in entries), *recent]
        if any(not isinstance(item, str) or not item for item in all_ids):
            raise ValueError("invalid archive message identities")
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("duplicate archive message identity")
        index = next(
            (index for index, item in enumerate(entries) if item["message_id"] == reference.message_id),
            None,
        )
        if index is None:
            raise LookupError("message is not in the archive")
        entry = entries[index]
        kind = entry.get("kind")
        expected = {"message_id", "kind", "body_ref", "sources" if kind == "original" else "origin"}
        if kind not in ("original", "reference") or set(entry) != expected:
            raise ValueError("invalid archive entry")
        _text(entry["body_ref"], "body_ref")
        if kind == "original":
            _sources(entry["sources"])
        else:
            _reference(entry["origin"])

        # 只读清单索引，不加载其他消息 Blob。清单本身不可读时，已发布的
        # 归档条目仍提供明确版本；正文必须继续通过自身内容摘要与身份检查。
        source_ref = _text(payload.get("source_context_ref"), "source_context_ref")
        try:
            raw_manifest = self.events.blob_store.get_text(source_ref)
        except OSError:
            raw_manifest = None
        if raw_manifest is not None:
            manifest = json.loads(raw_manifest)
            refs = manifest.get("message_refs") if isinstance(manifest, dict) else None
            if (
                not isinstance(manifest, dict) or manifest.get("schema_version") != 1
                or not isinstance(refs, list) or len(refs) != len(all_ids)
                or not all(isinstance(ref, str) for ref in refs)
            ):
                raise ValueError("invalid source window index")
            if kind == "original" and refs[len(prefix) + index] != entry["body_ref"]:
                raise ValueError("archive entry points to a different source version")
        return entry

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
