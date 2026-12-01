from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from typing import Any,Mapping
from langchain_core.messages import BaseMessage,RemoveMessage
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import EventRecord
from  web_agent.domain.state import State

@dataclass(frozen=True,slots=True)
class NodeOutputRecorder:
    """
       将 LangGraph 节点输出中的新增消息保存为事件。

       这个类不执行节点，也不修改 State。
       它只负责：

           节点输出
               ↓
           找出 messages
               ↓
           交给 EventRecorder
    """
    recorder: EventRecorder
    def record_update(
            self,
            *,
            thread_id: str,
            node_name: str,
            state_before: State,
            update:Mapping[str, Any]
    )->list[EventRecord]:
        """
                记录一次节点执行所产生的消息。

                state_before：
                    节点执行前的状态，用来构造稳定的执行身份。

                update：
                    节点返回的增量，例如：

                        {
                            "messages": [result],
                            "recon_iteration": 2,
                        }
        """
        messages=self._extract_messages(update)
        if not messages:
            return []
        execution_key=self.execution_key(
            node_name=node_name,
            state=state_before,
        )
        records:list[EventRecord] = []
        for index,message in enumerate(messages):
            if isinstance(message,RemoveMessage):
                continue
            records.extend(
                self.recorder.record_message(
                    thread_id=thread_id,
                    message=message,
                    intent_id=state_before.get(
                        "current_intent_id"
                    ),
                    source_key=(
                        f"{execution_key}:message-{index}"
                    )
                )
            )
        return records

    @staticmethod
    def _extract_messages(
            update: Mapping[str, Any]
    )->list[BaseMessage]:
         """
        兼容两种节点返回形式：

            {"messages": message}

        以及：

            {"messages": [message1, message2]}
        """
         raw_messages=update.get("messages")
         if raw_messages is None:
             return []
         if isinstance(raw_messages,BaseMessage):
             return [raw_messages]
         if not isinstance(raw_messages,(list,tuple)):
             raise TypeError(
                 "node update 'messages' must be"
                 "a BaseMessage, list or tuple"
             )
         messages:list[BaseMessage] = []
         for item in raw_messages:
             if not isinstance(item,BaseMessage):
                 raise TypeError(
                     "node update contains a non-message:"
                     f"{type(item).__name__}"
                 )
             messages.append(item)
         return messages

    @staticmethod
    def execution_key(
            *,
            node_name: str,
            state:State
    )->str:
        """
                根据节点执行前状态构造稳定身份。

                当前图仍是串行结构，因此可以使用：
                - tier
                - recon_iteration
                - exploit_iteration
                - epoch

                区分同一节点的多次合法执行。
        """
        tier=state.get("tier",0)
        recon_iteration=state.get("recon_iteration",0)
        exploit_iteration=state.get("exploit_iteration",0)
        epoch=state.get("epoch",0)
        key = (
            f"node:{node_name}"
            f":tier-{tier}"
            f":recon-{recon_iteration}"
            f":exploit-{exploit_iteration}"
            f":epoch-{epoch}"
        )
        if progress := state.get("round_progress"):
            key += (
                f":analysis-{progress.get('analysis_entries', 0)}"
                f":review-{int(progress.get('review_pending', False))}-{progress.get('review_entries', 0)}"
            )
        if state.get("context_control"):
            # 同一业务计数下，调用前节点也可能合法执行多次（如历史回查循环）。
            digest = hashlib.sha256(json.dumps(
                state["context_control"], sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            key += f":context-{digest}"
        return key

    def normalize_update(
            self,
            *,
            thread_id: str,
            node_name: str,
            state_before: State,
            update:Mapping[str, Any]
    )->dict[str, Any]:
        if any(
            not message.id
            for message in state_before.get("messages",[])
        ):
            raise ValueError(
                "state_before messages must already have ids"
            )
        normalized=dict(update)
        if normalized.get("messages") is None:
            normalized.pop("messages", None)
            return normalized
        execution_key=self.execution_key(
            node_name=node_name,
            state=state_before,
        )
        messages:list[BaseMessage]=[]
        for index,message in enumerate(
            self._extract_messages(update)
        ):
            copied=message.model_copy(deep=True)
            if isinstance(copied,RemoveMessage):
                if not copied.id:
                    raise ValueError(
                        "RemoveMessage must have a target id"
                    )

            elif not copied.id:
                copied.id=(
                    f"{thread_id}:{execution_key}:message-{index}"
                )
            if not isinstance(copied, RemoveMessage):
                copied = self.recorder.prepare_message(thread_id=thread_id, message=copied)
            messages.append(copied)

        normalized["messages"] = messages
        return normalized
