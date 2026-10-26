from __future__ import annotations
import json
from collections.abc import Sequence
from typing import Any
from langchain_core.messages import BaseMessage,RemoveMessage,message_to_dict,messages_from_dict

from web_agent.event_store import BlobStore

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
    )->str:
        _validate(messages)
        serialized=[
            _encode(message_to_dict(message))
            for message in messages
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
            content_ref:str
    )->list[BaseMessage]:
        return [
            message
            for message, _ in self.load_with_refs(content_ref=content_ref)
        ]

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
