from __future__ import annotations

from collections.abc import Callable,Mapping
from dataclasses import dataclass
from typing import Any,TypeAlias,cast

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.domain.state import State
from web_agent.runtime.state_projector import StateProjector
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.trace import note_terminal_commit

NextNodeResolver:TypeAlias=Callable[
    [State],
    str | None,
]

def fixed_next_node(
        next_node:str | None,
)->NextNodeResolver:
    """
        为固定边创建 next_node resolver。

        这是一个闭包：
        返回的 resolve() 会记住 next_node。
    """
    def resolve(_:State)->str | None:
        return next_node
    return resolve

def _build_routing_state(
        *,
        state_before:State,
        structed_state:State,
        update:Mapping[str, Any],
)->State:
    """
        StateProjector 故意排除了 messages。

        但 recon_router、exploit_router 等路由函数
        需要读取节点执行后的 messages，因此这里构造一个
        只用于路由判断的临时 State。
    """
    routing_state:dict[str,Any]=dict(
        structed_state
    )

    old_messages=state_before.get("messages",[])
    message_update=update.get("messages")

    if message_update is None:
        merged_messages=list(old_messages)

    else:
        merged_messages=add_messages(
            old_messages,
            message_update,
        )

    routing_state["messages"]=merged_messages

    return cast(State,routing_state)

@dataclass(frozen=True,slots=True)
class NodePersistence:
    """
        编排节点执行后的持久化流程。

        顺序：
        1. 保存新增消息事件；
        2. 计算结构化 State_after；
        3. 构造临时 routing_state；
        4. 计算 next_node；
        5. 保存 Checkpoint。
    """
    event_bridge:NodeOutputRecorder
    state_projector:StateProjector
    checkpoint_store:CheckpointStore
    context_snapshots:ContextSnapshotStore

    def commit(
            self,
            *,
            thread_id:str,
            node_name:str,
            state_before:State,
            update:Mapping[str, Any],
            next_node_resolver:NextNodeResolver,
            window_replacements:tuple[BaseMessage, ...]=(),
            round_snapshot_pending: bool = False,
    )->dict[str,Any]:
        normalized_update=self.event_bridge.normalize_update(
            thread_id=thread_id,
            node_name=node_name,
            state_before=state_before,
            update=update,
        )
        self.event_bridge.record_update(
            thread_id=thread_id,
            node_name=node_name,
            state_before=state_before,
            update=normalized_update,
        )
        if window_replacements:
            normalized_update["messages"] = [
                *normalized_update.get("messages", ()), *window_replacements,
            ]

        structed_state=(
            self.state_projector.apply(
                state_before=state_before,
                update=normalized_update,
            )
        )

        routing_state=_build_routing_state(
            state_before=state_before,
            structed_state=structed_state,
            update=normalized_update,
        )

        next_node=next_node_resolver(
            routing_state
        )

        if next_node is not None and not isinstance(
            next_node,
            str
        ):
            raise TypeError(
                "next_node resolver must return str or None"
            )

        execution_key=(
            self.event_bridge.execution_key(
                node_name=node_name,
                state=state_before,
            )
        )

        context_ref=self.context_snapshots.save(
            messages=routing_state.get("messages",[]),
            thread_id=thread_id,
            history_codec=self.event_bridge.recorder.history_codec,
        )
        self.checkpoint_store.save(
            thread_id=thread_id,
            checkpoint_key=(
                f"{execution_key}:after"
            ),
            state=structed_state,
            next_node=next_node,
            context_ref=context_ref,
            round_snapshot_pending=round_snapshot_pending,
        )

        note_terminal_commit(thread_id, next_node)
        return normalized_update
