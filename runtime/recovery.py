from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.messages import BaseMessage

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.domain.state import State
from web_agent.storage.history.codec import _HistoryMessageCodec


@dataclass(frozen=True, slots=True)
class RecoveryView:
    """
    一次 Checkpoint 对应的恢复数据。

    frozen=True 防止字段重新赋值，
    但不会深度冻结内部的字典或消息对象。
    """

    checkpoint_event_id: str
    checkpoint_sequence: int
    next_node: str | None
    context_ref: str | None

    structured_state: dict[str, Any]

    # Python 语法：
    # tuple[BaseMessage, ...] 表示任意长度的消息元组。
    #
    # None：没有保存可恢复窗口。
    # ()：保存过窗口，而且窗口确实为空。
    active_messages: tuple[BaseMessage, ...] | None

    # None 表示没有请求加载历史。
    # () 表示已加载，但没有历史消息。
    message_history: tuple[BaseMessage, ...] | None = None

    def to_state(self) -> State:
        """根据结构化状态和活跃窗口，创建独立的 State。"""
        if self.active_messages is None:
            raise ValueError(
                "checkpoint has no context_ref; "
                "exact context restoration unavailable"
            )

        # 深复制嵌套字典、列表，避免后续运行修改恢复视图。
        restored = deepcopy(self.structured_state)

        # model_copy 是 Pydantic 提供的方法。
        # 每次生成独立消息对象，避免多次恢复共享可变对象。
        restored["messages"] = [
            message.model_copy(deep=True)
            for message in self.active_messages
        ]

        # Python 语法：cast 只向类型检查器声明类型。
        # 它不会执行运行时校验，也不会转换这个字典。
        return cast(State, restored)


class RecoveryLoader:
    def __init__(
        self,
        checkpoint_store: CheckpointStore,
        message_rebuilder: MessageRebuilder,
        context_snapshots: ContextSnapshotStore,
    ) -> None:
        self.checkpoint_store = checkpoint_store
        self.message_rebuilder = message_rebuilder
        self.context_snapshots = context_snapshots
        self.history_codec = _HistoryMessageCodec(checkpoint_store.event_store)

    def load_latest(
        self,
        *,
        thread_id: str,
        include_history: bool = False,
    ) -> RecoveryView | None:
        checkpoint = self.checkpoint_store.load_latest(
            thread_id=thread_id
        )

        if checkpoint is None:
            return None

        active_messages: tuple[BaseMessage, ...] | None = None

        if checkpoint.context_ref is not None:
            # 依据 Checkpoint 明确引用的窗口恢复。
            #
            # Blob 缺失、损坏或格式错误时，让异常向上传播。
            # 不能用原始历史代替这个窗口。
            active_messages = tuple(
                self.context_snapshots.load(
                    content_ref=checkpoint.context_ref,
                    thread_id=thread_id,
                    history_codec=self.history_codec,
                )
            )

        message_history: tuple[BaseMessage, ...] | None = None

        if include_history:
            # 回顾历史时仍以当前 Checkpoint 为序号边界，
            # 排除它之后尚未提交的消息。
            message_history = tuple(
                self.message_rebuilder.load_messages(
                    thread_id=thread_id,
                    end_sequence=checkpoint.sequence,
                )
            )

        return RecoveryView(
            checkpoint_event_id=checkpoint.event_id,
            checkpoint_sequence=checkpoint.sequence,
            next_node=checkpoint.next_node,
            context_ref=checkpoint.context_ref,
            structured_state=checkpoint.state,
            active_messages=active_messages,
            message_history=message_history,
        )
