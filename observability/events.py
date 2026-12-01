from __future__ import annotations
from typing import Any,Mapping,Protocol
import json

from langchain_core.messages import message_to_dict
from langchain_core.messages import AIMessage,BaseMessage,HumanMessage,SystemMessage,ToolMessage
from web_agent.storage.events import EventType, EventRecord, EventStore
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.domain.tool_results import tool_failure_kind
from web_agent.shared.message_privacy import without_reasoning


class EventWriter(Protocol):
    """
       Python 高级语法：Protocol（结构化类型）。

       EventRecorder 不关心传入对象是不是 EventStore，
       只关心它有没有符合要求的 append() 方法。

       这类似于“鸭子类型”的静态类型版本：

           如果它走起来像鸭子、叫起来像鸭子，
           那么就可以把它当成鸭子。

       好处：
       - 正式运行时可以传入 EventStore；
       - 测试时可以传入内存版 FakeEventStore；
       - EventRecorder 不依赖具体的数据库实现。
    """
    def append(
            self,
            *,
            thread_id: str,
            event_type: EventType,
            content: Any,
            dedupe_key: str | None = None,
            role: str | None = None,
            intent_id: str | None = None,
            token_count: int=0,
            metadata: Mapping[str, Any] | None = None,
            created_at: str | None = None,
    )-> EventRecord:
        ...

class EventRecorder:
    """
    将 LangChain 消息适配为长期事件。

    一条 AIMessage 可能产生多个事件：

    1. assistant_message
    2. tool_call
    3. tool_call
    4. ...
    """
    def __init__(self,writer:EventWriter, *, history_codec: _HistoryMessageCodec | None = None):
        self.writer = writer
        self.history_codec = history_codec
        if self.history_codec is None and isinstance(writer, EventStore):
            self.history_codec = _HistoryMessageCodec(writer)

    def prepare_message(self, *, thread_id: str, message: BaseMessage) -> BaseMessage:
        """先固定历史展示，再将同一份消息返回运行窗口。"""
        if self.history_codec is not None:
            return without_reasoning(self.history_codec.prepare(thread_id=thread_id, message=message))
        if "history_reference" in message.additional_kwargs or "history_view" in message.additional_kwargs:
            raise ValueError("history reference requires a message codec")
        return without_reasoning(message)

    @staticmethod
    def _semantic_content(message: BaseMessage) -> Any:
        if "history_reference" in message.additional_kwargs:
            return {
                "history_reference": message.additional_kwargs["history_reference"],
                "history_view": message.additional_kwargs["history_view"],
            }
        return message.content

    def record_message(
            self,
            *,
            thread_id:str,
            message:BaseMessage,
            intent_id:str | None = None,
            source_key:str | None = None
    )->list[EventRecord]:
        """
        保存一条 LangChain 消息。

        source_key：
            当 message.id 不存在时，由调用方提供的稳定身份。

        返回 list[EventRecord]：
            因为 AIMessage 可能同时包含多次工具调用。
        """
        message = self.prepare_message(thread_id=thread_id, message=message)
        if self.history_codec is not None:
            message = self.history_codec.to_storage(thread_id=thread_id, message=message)
        match message:
            case SystemMessage():
                records = [
                    self._record_simple_message(
                        thread_id=thread_id,
                        message=message,
                        event_type=EventType.SYSTEM_MESSAGE,
                        role="system",
                        intent_id=intent_id,
                        source_key=source_key
                    )
                ]
            case HumanMessage():
                records = [
                    self._record_simple_message(
                        thread_id=thread_id,
                        message=message,
                        event_type=EventType.USER_MESSAGE,
                        role="user",
                        intent_id=intent_id,
                        source_key=source_key
                    )
                ]
            case AIMessage():
                records=self._record_ai_message(
                        thread_id=thread_id,
                        message=message,
                        intent_id=intent_id,
                        source_key=source_key
                    )
            case ToolMessage():
                records = [
                    self._record_tool_result(
                        thread_id=thread_id,
                        message=message,
                        intent_id=intent_id,
                    )
                ]
            case _:
                raise TypeError(
                    "unsupported message type: "
                    f"{type(message).__name__}"
                )

        fallback_key=source_key
        if isinstance(message,ToolMessage) and fallback_key is None:
            fallback_key=f"tool-result:{message.tool_call_id}"

        identity=self._message_identity(
            message=message,
            source_key=fallback_key,
        )
        snapshot=message_to_dict(message)

        json.dumps(snapshot,ensure_ascii=False)
        records.append(
            self.writer.append(
                thread_id=thread_id,
                dedupe_key=f"message-snapshot:{identity}",
                event_type=EventType.MESSAGE_SNAPSHOT,
                role=message.type,
                intent_id=intent_id,
                content=snapshot,
                metadata={"message_id": message.id},
            )
        )
        return records

    def _record_simple_message(
            self,
            *,
            thread_id:str,
            message:BaseMessage,
            event_type:EventType,
            role:str,
            intent_id:str | None,
            source_key:str | None
    )->EventRecord:
        identity=self._message_identity(
            message=message,
            source_key=source_key,
        )
        return self.writer.append(
            thread_id=thread_id,
            dedupe_key=f"message:{identity}",
            event_type=event_type,
            role=role,
            intent_id=intent_id,
            content=self._semantic_content(message),
            metadata={
                "message_id": message.id,
                "message_class":type(message).__name__,
                "name":message.name,
            },
        )

    @staticmethod
    def _message_identity(
            *,
            message: BaseMessage,
            source_key:str | None = None
    )->str:
        if source_key:
            return source_key
        if message.id:
            return str(message.id)
        raise ValueError(
            "message has no id; provide a stable source_key"
        )

    def _record_ai_message(
            self,
            *,
            thread_id:str,
            message:AIMessage,
            intent_id:str | None,
            source_key:str | None
    )->list[EventRecord]:
        identity=self._message_identity(
            message=message,
            source_key=source_key,
        )
        records: list[EventRecord] = []
        usage_metadate=dict(
            message.usage_metadata or {}
        )
        records.append(
            self.writer.append(
                thread_id=thread_id,
                dedupe_key=f"message:{identity}",
                event_type=EventType.ASSISTANT_MESSAGE,
                role="assistant",
                intent_id=intent_id,
                content=self._semantic_content(message),
                token_count=self._output_token_count(
                    message
                ),
                metadata={
                    "message_id": message.id,
                    "message_class":type(message).__name__,
                    "usage_metadata":usage_metadate,
                    "tool_call_count":len(
                        message.tool_calls
                    )
                }
            )
        )
        for index,tool_call in enumerate(
            message.tool_calls
        ):
            tool_call_id=(
                tool_call.get("id")
                or f"index-{index}"
            )
            records.append(
                self.writer.append(
                    thread_id=thread_id,
                    dedupe_key=(
                        f"tool_call:{identity}:"
                        f"index-{index}"
                    ),
                    event_type=EventType.TOOL_CALL,
                    role="assistant",
                    intent_id=intent_id,
                    content={
                        "name": tool_call.get("name"),
                        "args": tool_call.get("args",{}),
                    },
                    metadata={
                        "message_id": message.id,
                        "tool_call_id": tool_call_id,
                        "tool_index": index,
                    }
                )
            )
        return records

    @staticmethod
    def _output_token_count(
            message:AIMessage
    )->int:
        usage=message.usage_metadata or {}
        return int(usage.get("output_tokens") or 0)

    def _record_tool_result(
            self,
            *,
            thread_id:str,
            message:ToolMessage,
            intent_id:str | None,
    )->EventRecord:
        tool_call_id=message.tool_call_id
        if not tool_call_id:
            raise ValueError(
                "ToolMessage has no tool_call_id"
            )
        failure_kind = tool_failure_kind(message)
        return self.writer.append(
            thread_id=thread_id,
            dedupe_key=(
                f"tool-result:{tool_call_id}"
            ),
            event_type=EventType.TOOL_RESULT,
            role="tool",
            intent_id=intent_id,
            content=self._semantic_content(message),
            metadata={
                "message_id": message.id,
                "tool_call_id": tool_call_id,
                "tool_name":message.name,
                "status": "error" if failure_kind else message.status,
                **({"message_status": message.status} if failure_kind and message.status != "error" else {}),
                **({"failure_kind": failure_kind} if failure_kind else {}),
            }
        )
