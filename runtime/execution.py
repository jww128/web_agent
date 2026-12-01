"""从持久化 Checkpoint 重建一次独立的图执行。"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import State


def compile_from_entry(
    builder: StateGraph,
    *,
    entry_node: str,
) -> CompiledStateGraph:
    """为没有 START 路由的新 builder 指定入口，并编译为独立执行图。

    恢复状态由 EventStore 提供，因此不再启用 LangGraph Checkpointer。
    每次 invoke 都以本次传入的完整 State 为起点。
    """
    if entry_node not in builder.nodes:
        raise ValueError(f"unknown entry node: {entry_node}")

    # Python 语法：生成器表达式配合 any()，检查已有的普通起始边。
    # 条件起始边也必须检查，避免一次启动同时走入多个入口。
    if (
        any(source == START for source, _ in builder.edges)
        or builder.branches.get(START)
    ):
        raise ValueError("builder already has a START route")

    builder.add_edge(START, entry_node)
    return builder.compile(checkpointer=False)


def resume_thread(
    *,
    thread_id: str,
    loader: RecoveryLoader,
    graph_factory: Callable[[str], CompiledStateGraph],
) -> State:
    """从最近已提交节点之后继续运行，返回最终 State。

    graph_factory 接收 next_node，并返回通过 compile_from_entry 编译的图。
    完成的任务不构建图；恢复或执行失败时，异常直接向调用方传播。
    本接口面向当前串行图，不提供同一线程的并发恢复锁。
    """
    view = loader.load_latest(thread_id=thread_id)
    if view is None:
        raise LookupError(f"checkpoint not found for thread: {thread_id}")

    # 先验证并复制消息窗口。缺少 context_ref 的旧数据不能用于精确续跑。
    restored = view.to_state()
    if view.next_node != "snapshot":
        # Early 4F-2 checkpoints published the snapshot before continuing or ending.
        loader.checkpoint_store.ensure_round_snapshot(
            thread_id=thread_id, checkpoint_event_id=view.checkpoint_event_id,
        )
    if view.next_node is None:
        return restored

    # Python 语法：Callable[[str], CompiledStateGraph] 表示接收字符串、
    # 返回已编译图的函数。延迟调用它，让结束分支无需构建图。
    graph = graph_factory(view.next_node)
    result = graph.invoke(
        restored,
        config={"configurable": {"thread_id": thread_id}},
    )

    # cast 仅告知类型检查器返回结构，不执行运行时转换或验证。
    return cast(State, result)
