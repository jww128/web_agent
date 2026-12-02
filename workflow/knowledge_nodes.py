"""Instance-local workflow node factories with explicit dependencies."""
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages
from web_agent.domain.state import State
from web_agent.observability.console import show_tool_results
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.workflow.policy import history_calls_allowed


def make_knowledge_nodes(
    *,
    analysis_profile,
    boundaries,
    bounded_history_node,
    persistence,
    rag,
    rag_console,
):
    def context_analyze(state: State, config: RunnableConfig):
        if rag is None:
            return boundaries[analysis_profile(state)].invoke(state, config)
        entry = {}
        if rag is not None:
            thread_id = config["configurable"]["thread_id"]
            context = state.get("rag_context", {})
            scope = [state.get("branch_control", {}).get("branch_id", "root"), state.get("tier", 0)]
            automatic = state.get("rag_control", {}).get("automatic", {})
            node = None
            if state.get("round_progress", {}).get("review_pending") and automatic.get("scope") != scope:
                node = "rag_prepare"
            elif (not state.get("round_progress", {}).get("review_pending")
                  and context.get("selection_event_id") and not context.get("prepared_event_id")
                  and context.get("branch_id") == scope[0]):
                node = "rag_material"
            if node is not None:
                gate = persistence.commit(thread_id=thread_id, node_name=node + "_gate", state_before=state,
                    update={}, next_node_resolver=fixed_next_node(node))
                prepared = rag_prepare(state, config) if node == "rag_prepare" else rag_material(state, config)
                entry = {**gate, **prepared}
                state = {**state, **entry, "messages": add_messages(state["messages"], entry.get("messages", []))}
        update = boundaries[analysis_profile(state)].invoke(state, config)
        return {**entry, **update, "messages": [*entry.get("messages", []), *update.get("messages", [])]}


    def analyze_tool(state: State, config: RunnableConfig):
        if rag is not None:
            thread_id = config["configurable"]["thread_id"]
            mark = rag_console.begin(thread_id)
            control = dict(state.get("rag_control", {}))
            pending = control.get("pending_tools", {})
            entry_update = {}
            if pending.get("message_id") != state["messages"][-1].id:
                allowed, quota = rag.allocation(state, thread_id)
                control.update(quota=quota, pending_tools={"message_id": state["messages"][-1].id,
                                                           "allowed": sorted(allowed)})
                entry_update = persistence.commit(thread_id=thread_id, node_name="analyze_tool_reserve",
                    state_before=state, update={"rag_control": control},
                    next_node_resolver=fixed_next_node("analyze_tool"))
                state = {**state, **entry_update}
            update = bounded_history_node.invoke(state, config={**config, "max_concurrency": 1})
            control = dict(state["rag_control"])
            pending = control.pop("pending_tools")
            quota = control["quota"]
            control = rag.remember_pages({**state, "rag_control": control}, thread_id, update.get("messages", []))
            progress = state.get("round_progress", {})
            update.update(rag_control=control, round_progress={**progress,
                "analysis_entries": progress.get("analysis_entries", 1),
                "analysis_rounds": progress.get("analysis_rounds", 1),
                "resource_entries": progress.get("resource_entries", 0) + 1,
                "history_calls": max(progress.get("history_calls", 0), quota.get("history_base", 0) + len(quota["history"])),
                "history_pending": bool(pending["allowed"]),
            })
            committed = persistence.commit(thread_id=thread_id, node_name="analyze_tool", state_before=state,
                update=update, next_node_resolver=fixed_next_node("context_analyze"))
            rag_console.tools(thread_id, state, {**state, **committed}, committed.get("messages", ()), mark)
            show_tool_results(committed.get("messages", ()))
            return {**entry_update, **committed}
        used = len(history_calls_allowed(state))
        update = bounded_history_node.invoke(state, config=config)
        progress = state.get("round_progress", {})
        # 旧检查点可能已经提交了工具请求，但尚无独立的分析计数。
        update = {
            **update,
            "round_progress": {
                **progress,
                "analysis_entries": progress.get("analysis_entries", 1),
                "analysis_rounds": progress.get("analysis_rounds", 1),
                "history_calls": progress.get("history_calls", 0) + used,
                "history_pending": bool(used),
            },
        }
        committed = persistence.commit(
            thread_id=config["configurable"]["thread_id"], node_name="analyze_tool",
            state_before=state, update=update, next_node_resolver=fixed_next_node("context_analyze"),
        )
        show_tool_results(committed.get("messages", ()))
        return committed


    def rag_prepare(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        mark = rag_console.begin(thread_id) if rag_console is not None else None
        source = persistence.checkpoint_store.load_latest(thread_id=thread_id)
        update = rag.automatic(state, thread_id, source.event_id) if (
            rag is not None and state.get("round_progress", {}).get("review_pending")) else {}
        committed = persistence.commit(thread_id=thread_id, node_name="rag_prepare", state_before=state,
            update=update, next_node_resolver=fixed_next_node("context_analyze"))
        if rag is not None and update:
            rag_console.automatic(thread_id, {**state, **committed}, mark)
        return committed


    def rag_select(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        mark = rag_console.begin(thread_id) if rag_console is not None else None
        source = persistence.checkpoint_store.load_latest(thread_id=thread_id)
        update = rag.select(state, thread_id, source.event_id) if rag is not None else {}
        next_node = "rollback_prepare" if state.get("branch_control", {}).get("preparation") else "retry"
        committed = persistence.commit(thread_id=thread_id, node_name="rag_select", state_before=state,
            update=update, next_node_resolver=fixed_next_node(next_node))
        if rag_console is not None and update:
            rag_console.selection(thread_id, {**state, **committed}, mark)
        return committed


    def rag_material(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        mark = rag_console.begin(thread_id) if rag_console is not None else None
        source = persistence.checkpoint_store.load_latest(thread_id=thread_id)
        update = rag.prepare(state, thread_id, source.event_id) if rag is not None else {}
        committed = persistence.commit(thread_id=thread_id, node_name="rag_material", state_before=state,
            update=update, next_node_resolver=fixed_next_node("context_analyze"))
        if rag_console is not None and update:
            rag_console.material(thread_id, {**state, **committed}, committed.get("messages", ()), mark)
        return committed

    return (context_analyze, analyze_tool, rag_prepare, rag_select, rag_material)
