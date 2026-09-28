from __future__ import annotations

import logging

from collections.abc import  Callable,Mapping
from typing import Any,Literal,Protocol,TypeAlias
from langchain_core.runnables import RunnableConfig
from functools import wraps

from web_agent.graph_event_bridge import NodeOutputRecorder
from web_agent.state import State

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
    bridge: NodeOutputRecorder,
    node_name: str,
    state: State,
    config: RunnableConfig,
    update: NodeUpdate,
    failure_policy: FailurePolicy,
) -> dict[str, Any]:
    normalized_update = dict(update)

    thread_id = _get_thread_id(config)

    try:
        bridge.record_update(
            thread_id=thread_id,
            node_name=node_name,
            state_before=state,
            update=normalized_update,
        )
    except Exception:
        if failure_policy == "raise":
            raise

        logger.exception(
            "failed to persist node events: node=%s",
            node_name,
        )

    return normalized_update


def wrap_function_node(
    *,
    node_name: str,
    node: FunctionNode,
    bridge: NodeOutputRecorder,
    failure_policy: FailurePolicy = "raise",
) -> RecordedNode:
    if failure_policy not in ("raise", "log"):
        raise ValueError(
            f"unsupported failure policy: {failure_policy}"
        )

    @wraps(node)
    def wrapped(
        state: State,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        update = node(state)

        # 同样是模块级函数，不需要 self。
        return _record_and_return(
            bridge=bridge,
            node_name=node_name,
            state=state,
            config=config,
            update=update,
            failure_policy=failure_policy,
        )

    return wrapped

def wrap_runnable_node(
    *,
    node_name: str,
    node:InvokableNode,
    bridge: NodeOutputRecorder,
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
            bridge=bridge,
            node_name=node_name,
            state=state,
            config=config,
            update=update,
            failure_policy=failure_policy,
        )
    return wrapped

