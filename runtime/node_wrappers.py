from __future__ import annotations

import logging

from collections.abc import  Callable,Mapping
from typing import Any,Literal,Protocol,TypeAlias
from langchain_core.runnables import RunnableConfig

from web_agent.runtime.node_persistence import NextNodeResolver,NodePersistence
from web_agent.domain.state import State

logger = logging.getLogger(__name__)

NodeUpdate:TypeAlias=Mapping[str,Any]

FunctionNode:TypeAlias=Callable[
    [State],
    NodeUpdate
]

RecordedNode:TypeAlias=Callable[
    [State,RunnableConfig],
    dict[str,Any]
]

FailurePolicy:TypeAlias=Literal[
    "raise",
    "log"
]

class InvokableNode(Protocol):
    def invoke(
            self,
            input: State,
            config: RunnableConfig | None = None,
    )->NodeUpdate:
        ...

def _get_thread_id(
    config: RunnableConfig,
) -> str:
    configurable = config.get("configurable")

    if not isinstance(configurable, Mapping):
        raise ValueError(
            "RunnableConfig has no configurable mapping"
        )

    thread_id = configurable.get("thread_id")

    if not isinstance(thread_id, str) or not thread_id:
        raise ValueError(
            "RunnableConfig has no valid thread_id"
        )

    return thread_id


def _record_and_return(
    *,
    persistence: NodePersistence,
    node_name: str,
    state: State,
    config: RunnableConfig,
    update: NodeUpdate,
    next_node_resolver: NextNodeResolver,
    failure_policy: FailurePolicy,
    round_snapshot_pending: bool = False,
) -> dict[str, Any]:

    thread_id = _get_thread_id(config)

    try:
        return persistence.commit(
            thread_id=thread_id,
            node_name=node_name,
            state_before=state,
            update=update,
            next_node_resolver=next_node_resolver,
            round_snapshot_pending=round_snapshot_pending,
        )
    except Exception:
        if failure_policy == "raise":
            raise

        logger.exception(
            "failed to persist node events: node=%s",
            node_name,
        )

    return dict(update)


def wrap_function_node(
    *,
    node_name: str,
    node: FunctionNode,
    persistence: NodePersistence,
    next_node_resolver: NextNodeResolver,
    failure_policy: FailurePolicy = "raise",
    round_snapshot_pending: bool = False,
) -> RecordedNode:
    if failure_policy not in ("raise", "log"):
        raise ValueError(
            f"unsupported failure policy: {failure_policy}"
        )

    def wrapped(
        state: State,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        update = node(state)

        # 同样是模块级函数，不需要 self。
        return _record_and_return(
            persistence=persistence,
            node_name=node_name,
            state=state,
            config=config,
            update=update,
            next_node_resolver=next_node_resolver,
            failure_policy=failure_policy,
            round_snapshot_pending=round_snapshot_pending,
        )

    return wrapped

def wrap_runnable_node(
    *,
    node_name: str,
    node:InvokableNode,
    persistence: NodePersistence,
    next_node_resolver: NextNodeResolver,
    failure_policy: FailurePolicy = "raise",
)->RecordedNode:
    if failure_policy not in ("raise", "log"):
        raise ValueError(
            f"unsupported failure policy: {failure_policy}"
        )
    def wrapped(
            state: State,
            config: RunnableConfig,
    )->dict[str, Any]:
        update=node.invoke(
            state,
            config=config,
        )
        return _record_and_return(
            persistence=persistence,
            node_name=node_name,
            state=state,
            config=config,
            update=update,
            next_node_resolver=next_node_resolver,
            failure_policy=failure_policy,
        )
    return wrapped

