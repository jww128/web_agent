"""历史引用的固定展示与轻量持久化；不生成摘要或淘汰运行消息。"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage, message_to_dict

from web_agent.domain.history import _AvailableHistory, _HistoryReference, _REFERENCE_TAG, _SOURCES_TAG, _RAG_REFERENCE_ONLY_TAG, _reference, _reference_stub, _sources
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.storage.events import EventStore, EventType
from web_agent.storage.history.knowledge_references import is_rag_reference
from web_agent.storage.history.pages import render_page
from web_agent.domain.tool_results import RESULT_LIMIT, tool_result
from web_agent.shared.message_privacy import without_history_reasoning, without_reasoning


_VIEW_TAG = "history_view"
_REASONS = {
    "not_found": "原文记录或内容缺失",
    "unreadable": "原文当前不可读取",
    "invalid_record": "引用或原文格式不一致",
}


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _item(result: _AvailableHistory) -> dict[str, Any]:
    return {
        "reference": result.reference.to_dict(),
        "status": "available" if result.message is not None else "missing",
        "reason": result.reason,
    }


def _check_item(value: object, *, related: bool = False) -> dict[str, Any]:
    keys = {"reference", "status", "reason"}
    if related:
        keys.add("further_references")
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("invalid history view item")
    _reference(value["reference"])
    if value["status"] == "available":
        if value["reason"] is not None:
            raise ValueError("available history item cannot have a missing reason")
    elif value["status"] == "missing":
        if not isinstance(value["reason"], str) or value["reason"] not in _REASONS:
            raise ValueError("invalid history missing reason")
    else:
        raise ValueError("invalid history availability status")
    if related:
        if not isinstance(value["further_references"], list):
            raise ValueError("invalid deeper history references")
        for ref in value["further_references"]:
            _reference(ref)
    return value


def _view(value: object, thread_id: str, reference: _HistoryReference) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "version", "thread_id", "primary", "related", "render_hash"
    }:
        raise ValueError("invalid history view descriptor")
    if type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("unsupported history view version")
    if value["thread_id"] != thread_id:
        raise ValueError("history view belongs to a different thread")
    primary = _check_item(value["primary"])
    if _reference(primary["reference"]) != reference:
        raise ValueError("history view does not match its reference")
    if not isinstance(value["related"], list):
        raise ValueError("invalid related history items")
    seen = {reference}
    for item in value["related"]:
        _check_item(item, related=True)
        ref = _reference(item["reference"])
        if ref in seen:
            raise ValueError("duplicate history view reference")
        seen.add(ref)
    digest = value["render_hash"]
    if (
        not isinstance(digest, str) or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise ValueError("invalid history render hash")
    return value


class _HistoryMessageCodec:
    """同一份引用规则供节点消息、事件日志和窗口快照复用。

    展示在首次生成时固定，持久化只保存描述符。旧缺失项不自动重试；
    恢复时原来可读的数据若已不可用，生成缺失占位并在本次运行中固定。
    """

    def __init__(self, event_store: EventStore) -> None:
        self.archives = _HistoryArchiveStore(event_store)

    def prepare(self, *, thread_id: str, message: BaseMessage) -> BaseMessage:
        metadata = message.additional_kwargs
        if _REFERENCE_TAG not in metadata:
            if _VIEW_TAG in metadata:
                raise ValueError("history view requires a history reference")
            return message
        if _SOURCES_TAG in metadata:
            raise ValueError("reference payload cannot also be new analysis")
        reference = _reference(metadata[_REFERENCE_TAG])
        # 先检查包装类型，不能把新调用请求误当成历史载荷清空。
        _reference_stub(message, reference)
        descriptor = metadata.get(_VIEW_TAG)
        if isinstance(descriptor, dict) and descriptor.get("version") == 2:
            return self._restore_page(thread_id, message, reference, descriptor)
        reference_only = _sources(metadata.get(_RAG_REFERENCE_ONLY_TAG, []))
        if descriptor is not None:
            descriptor = _view(descriptor, thread_id, reference)
            excluded = [item for item in descriptor["related"]
                        if is_rag_reference(self.archives.events, thread_id, _reference(item["reference"]))]
            for item in excluded:
                ref = _reference(item["reference"])
                if ref not in reference_only:
                    reference_only.append(ref)
            if (
                isinstance(message.content, str) and message.content
                and _digest(message.content) == descriptor["render_hash"]
                and not excluded
            ):
                # 已生成的内存视图保持不变，不重新探测缺失项或改写正文。
                return without_reasoning(message)
            primary = self._restore_item(thread_id, descriptor["primary"])
            related = [
                (self._restore_item(thread_id, item), item["further_references"])
                for item in descriptor["related"] if item not in excluded
            ]
        else:
            primary = self._read(thread_id, reference)
            related = []
            seen = {primary.reference}
            for ref in primary.sources:
                if is_rag_reference(self.archives.events, thread_id, ref):
                    if ref not in reference_only:
                        reference_only.append(ref)
                    continue
                result = self._read(thread_id, ref)
                if result.reference in seen:
                    continue
                seen.add(result.reference)
                related.append((result, [source.to_dict() for source in result.sources]))

        primary_item = _item(primary)
        related_items = [
            {**_item(result), "further_references": deepcopy(deeper)}
            for result, deeper in related
        ]
        missing = []
        if primary.message is None:
            missing.append(self._missing("主体", primary))
        available = []
        for index, (result, deeper) in enumerate(related, 1):
            label = f"R{index}"
            if result.message is None:
                missing.append(self._missing(label, result))
            else:
                available.append({
                    "标识": label,
                    "引用": result.reference.to_dict(),
                    "原文": message_to_dict(without_reasoning(result.message)),
                    "未展开引用": deepcopy(deeper),
                })
        # 固定外层结构，不把资料穿插进主体原文。内容、顺序和格式版本可重建。
        view_content = {
            "主体消息": {
                "引用": primary.reference.to_dict(),
                "原文": message_to_dict(without_reasoning(primary.message)) if primary.message is not None else None,
            },
            "关联资料": available,
            "缺失项": missing,
        }
        if reference_only:
            view_content["未展开知识引用"] = [ref.to_dict() for ref in reference_only]
        content = json.dumps(view_content, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        result = _reference_stub(message, primary.reference)
        result.content = content
        if reference_only:
            result.additional_kwargs[_RAG_REFERENCE_ONLY_TAG] = [ref.to_dict() for ref in reference_only]
        result.additional_kwargs[_VIEW_TAG] = {
            "version": 1,
            "thread_id": thread_id,
            "primary": primary_item,
            "related": related_items,
            "render_hash": _digest(content),
        }
        return result

    def prepare_page(
        self, *, thread_id: str, reference: _HistoryReference, cursor: str | None,
        tool_call_id: str,
    ) -> ToolMessage:
        payload, anchor = render_page(self.archives, thread_id, reference, cursor)
        content = json.dumps(payload, ensure_ascii=False)
        result = ToolMessage(name="read_history", tool_call_id=tool_call_id,
                             content=content, status="success" if payload["ok"] else "error")
        if anchor is not None:
            page_ref, _ = self.archives.events.blob_store.put_text(content)
            result.additional_kwargs.update({
                _REFERENCE_TAG: anchor.to_dict(),
                _VIEW_TAG: {
                    "version": 2, "thread_id": thread_id, "reference": anchor.to_dict(),
                    "cursor": cursor, "page_ref": page_ref,
                },
            })
        return result

    def _restore_page(self, thread_id, message, reference, descriptor):
        if (
            not isinstance(message, ToolMessage)
            or set(descriptor) != {"version", "thread_id", "reference", "cursor", "page_ref"}
            or descriptor["thread_id"] != thread_id
            or _reference(descriptor["reference"]) != reference
            or not isinstance(descriptor["page_ref"], str)
            or (descriptor["cursor"] is not None and not isinstance(descriptor["cursor"], str))
        ):
            raise ValueError("invalid history page descriptor")
        page_ref = descriptor["page_ref"]
        anchor = self.archives.events.get_event(reference.archive_event_id)
        if anchor is not None and (anchor.thread_id != thread_id or anchor.event_type != EventType.MESSAGE_ARCHIVE):
            raise ValueError("history page reference belongs to a different task or record type")
        if anchor is None and not is_rag_reference(self.archives.events, thread_id, reference):
            result = _reference_stub(message, reference)
            result.additional_kwargs[_VIEW_TAG] = deepcopy(descriptor)
            result.content = json.dumps(tool_result(
                "read_history", {}, kind="history_unavailable", error="历史分页来源不可核对",
            ), ensure_ascii=False)
            result.status = "error"
            return result
        if isinstance(message.content, str) and page_ref == f"sha256:{_digest(message.content)}":
            return without_reasoning(message)
        result = _reference_stub(message, reference)
        result.additional_kwargs[_VIEW_TAG] = deepcopy(descriptor)
        try:
            content = self.archives.events.blob_store.get_text(page_ref)
            if len(content.encode("utf-8")) > RESULT_LIMIT:
                raise ValueError("oversized history page")
            result.content = without_history_reasoning(content)
        except (OSError, ValueError):
            content = self._rebuild_rag_page(thread_id, reference, descriptor)
            if content is None:
                result.content = json.dumps(tool_result(
                    "read_history", {}, kind="history_unavailable", error="历史分页内容不可读取",
                ), ensure_ascii=False)
                result.status = "error"
                return result
            result.content = without_history_reasoning(content)
        try:
            payload = json.loads(result.content)
            if isinstance(payload, dict) and type(payload.get("ok")) is bool:
                result.status = "success" if payload["ok"] else "error"
        except ValueError:
            pass
        return result

    def _rebuild_rag_page(self, thread_id, reference, descriptor):
        if not is_rag_reference(self.archives.events, thread_id, reference):
            return None
        payload, anchor = render_page(self.archives, thread_id, reference, descriptor["cursor"])
        if anchor != reference or not payload["ok"]:
            return None
        content = json.dumps(payload, ensure_ascii=False)
        if len(content.encode("utf-8")) > RESULT_LIMIT or descriptor["page_ref"] != "sha256:" + _digest(content):
            return None
        self.archives.events.blob_store.restore_verified_text(descriptor["page_ref"], content)
        return content

    def to_storage(self, *, thread_id: str, message: BaseMessage) -> BaseMessage:
        prepared = self.prepare(thread_id=thread_id, message=message)
        if _REFERENCE_TAG not in prepared.additional_kwargs:
            return prepared
        stored = _reference_stub(
            prepared, _reference(prepared.additional_kwargs[_REFERENCE_TAG])
        )
        # 只复制格式、状态和引用。正文、artifact、临时展示元数据均不写入。
        stored.additional_kwargs[_VIEW_TAG] = deepcopy(prepared.additional_kwargs[_VIEW_TAG])
        return stored

    def _read(self, thread_id: str, reference: _HistoryReference) -> _AvailableHistory:
        return self.archives.read_available(thread_id=thread_id, reference=reference)

    def _restore_item(self, thread_id: str, item: dict[str, Any]) -> _AvailableHistory:
        reference = _reference(item["reference"])
        if item["status"] == "missing":
            return _AvailableHistory(reference, None, reason=item["reason"])
        result = self._read(thread_id, reference)
        # 已保存的版本引用不随解析结果重新定位。
        if result.reference != reference:
            return _AvailableHistory(reference, None, reason="invalid_record")
        return result

    @staticmethod
    def _missing(label: str, result: _AvailableHistory) -> dict[str, Any]:
        return {
            "标识": label,
            "引用": result.reference.to_dict(),
            "原因": _REASONS[result.reason or "invalid_record"],
        }
