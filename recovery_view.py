from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from langchain_core.messages import BaseMessage

from web_agent.checkpoint import CheckpointStore
from web_agent.message_rebuilder import MessageRebuilder

@dataclass(frozen=True,slots=True)
class RecoveryView:
    """某次已完成 Checkpoint 对应的只读恢复视图。"""
    checkpoint_event_id:str
    checkpoint_sequence:int
    next_node:str | None

    structured_state:dict[str, Any]

    message_history:tuple[BaseMessage,...]

class RecoveryLoader:
    def __init__(
            self,
            checkpoint_store: CheckpointStore,
            message_rebuilder: MessageRebuilder,
    )->None:
        self.checkpoint_store = checkpoint_store
        self.message_rebuilder = message_rebuilder

    def load_latest(
            self,
            *,
            thread_id:str
    )->RecoveryView | None:
        checkpoint=self.checkpoint_store.load_latest(thread_id=thread_id)
        if checkpoint is None:
            return None

        messages=self.message_rebuilder.load_messages(
            thread_id=thread_id,
            end_sequence=checkpoint.sequence
        )

        if not messages:
            raise ValueError(
                "checkpoint exists, but no message snapshots "
                "where found before it"
            )

        return RecoveryView(
            checkpoint_event_id=checkpoint.event_id,
            checkpoint_sequence=checkpoint.sequence,
            next_node=checkpoint.next_node,
            structured_state=checkpoint.state,
            message_history=tuple(messages),
        )