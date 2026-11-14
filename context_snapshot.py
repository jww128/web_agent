from __future__ import annotations
import json
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING
from langchain_core.messages import BaseMessage,RemoveMessage,message_to_dict,messages_from_dict

from web_agent.event_store import BlobStore
from web_agent.message_privacy import without_reasoning

if TYPE_CHECKING:
    from web_agent._history_codec import _HistoryMessageCodec

def _encode(value: Any)->str:
    """生成形式稳定、严格的json"""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",",":"),
        allow_nan=False,
    )

def _validate(messages: Sequence[BaseMessage]) -> None:
    seen:set[str]=set()
    for message in messages:
        if not isinstance(message,BaseMessage):
            raise TypeError("context contains a non-message")

        if isinstance(message,RemoveMessage):
            raise ValueError(
                "apply RemoveMessage before saving context"
            )

        if not message.id:
            raise ValueError("context message has no id")

        if message.id in seen:
            raise ValueError(
                f"duplicate context message id: {message.id}"
            )
        seen.add(message.id)

class ContextSnapshotStore:
    """按内容引用保存、恢复一个已经完成消息合并的窗口。"""
    def __init__(self,blob_store:BlobStore) -> None:
        self.blob_store = blob_store

    def save(
            self,
            *,
            messages: Sequence[BaseMessage],
            thread_id: str | None = None,
            history_codec: _HistoryMessageCodec | None = None,
    )->str:
        _validate(messages)
        stored = []
        for message in messages:
            if history_codec is not None:
                if not isinstance(thread_id, str) or not thread_id:
                    raise ValueError("history codec requires a thread_id")
                message = history_codec.to_storage(thread_id=thread_id, message=message)
            elif "history_reference" in message.additional_kwargs:
                # 归档内部可保存已经轻量化的引用；展开载荷必须通过 codec。
                from web_agent._history_archive import _reference, _reference_stub

                stub = _reference_stub(message, _reference(message.additional_kwargs["history_reference"]))
                if message_to_dict(stub) != message_to_dict(message):
                    raise ValueError("expanded history reference requires a message codec")
            elif "history_view" in message.additional_kwargs:
                raise ValueError("history view requires a history reference")
            stored.append(without_reasoning(message))
        serialized=[
            _encode(message_to_dict(message))
            for message in stored
        ]
        refs:list[str]=[]
        for raw in serialized:
            content_ref,_=self.blob_store.put_text(raw)
            refs.append(content_ref)

        manifest={
            "schema_version":1,
            "message_refs":refs,
        }
        manifest_ref,_=self.blob_store.put_text(
            _encode(manifest)
        )
        return manifest_ref

    def load(
            self,
            *,
            content_ref:str,
            thread_id: str | None = None,
            history_codec: _HistoryMessageCodec | None = None,
    )->list[BaseMessage]:
        messages = [
            message
            for message, _ in self.load_with_refs(content_ref=content_ref)
        ]
        if history_codec is not None:
            if not isinstance(thread_id, str) or not thread_id:
                raise ValueError("history codec requires a thread_id")
            messages = [history_codec.prepare(thread_id=thread_id, message=message) for message in messages]
        return [without_reasoning(message) for message in messages]

    def load_with_refs(
            self,
            *,
            content_ref: str,
    ) -> list[tuple[BaseMessage, str]]:
        """按同一份不可变清单读取消息及其版本引用，不重新保存正文。"""
        manifest=json.loads(
            self.blob_store.get_text(content_ref)
        )
        if (
            not isinstance(manifest,dict)
            or manifest.get("schema_version") != 1
        ):
            raise ValueError(
                "unsupported context snapshot schema"
            )

        refs=manifest.get("message_refs")

        if not isinstance(refs,list) or not all(
                isinstance(ref, str) for ref in refs
        ):
            raise ValueError("invalid context message_refs")

        payloads:list[dict[str,Any]]=[]
        for ref in refs:
            payload=json.loads(
                self.blob_store.get_text(ref)
            )
            if not isinstance(payload,dict):
                raise ValueError(
                    "invalid context message payload"
                )
            payloads.append(payload)

        messages=messages_from_dict(payloads)
        _validate(messages)

        # Python 语法：strict=True 要求两个序列长度一致，避免静默错配版本。
        return list(zip(messages, refs, strict=True))
