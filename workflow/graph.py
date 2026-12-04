"""Graph wiring only; production dependencies arrive from app.bootstrap."""
from collections.abc import Mapping
from langgraph.graph import END, StateGraph
import os
from web_agent.context.settings import ContextSettings
from web_agent.domain.fact_fields import configured_fact_fields
from web_agent.domain.state import State
from web_agent.models.gateway import ModelGateway
from web_agent.observability.trace import TraceRecorder, attach_trace
from web_agent.observability.rag_console import RagConsole
from web_agent.observability.rollback_console import show_rollback_progress
from web_agent.rag.client import RagSettings
from web_agent.rag.runtime import RagPolicy, RagRuntime
from web_agent.runtime.execution import compile_from_entry
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node
from web_agent.runtime.tool_execution import make_tool_node
from web_agent.tools.packs.knowledge.tools import complete_legacy_knowledge_call
from web_agent.workflow.knowledge_nodes import make_knowledge_nodes
from web_agent.workflow.nodes import (
    analyze_node,
    exploit_node,
    make_execution_nodes,
    recon_node,
    retry_node,
    verify_node,
)
from web_agent.workflow.policy import history_calls_allowed
from web_agent.workflow.profiles import make_profiles
from web_agent.workflow.progress_nodes import make_progress_nodes
from web_agent.workflow.rollback_nodes import make_rollback_node
from web_agent.workflow.routes import loop_router, make_routes


def build_graph(
        *,
        persistence: NodePersistence,
        entry_node: str = "recon",
        settings: ContextSettings | None = None,
        services=None,
        registered_fact_fields: Mapping[str, tuple[str, ...]] | None = None,
        max_rollbacks: int | None = None,
        rag_settings: RagSettings | None = None,
        rag_policy: RagPolicy | None = None,
        rag_client=None,
):
    settings = settings or ContextSettings.from_environment()

    rag_settings = rag_settings or (rag_client.settings if rag_client is not None else RagSettings.from_environment())

    rag_policy = rag_policy or RagPolicy.from_environment()

    if rag_client is not None and rag_client.settings != rag_settings:
        raise ValueError("injected RAG client settings do not match graph settings")

    configured = os.environ.get("WEB_AGENT_FACT_FIELDS")

    registry = configured_fact_fields(configured) if registered_fact_fields is None else registered_fact_fields

    fact_fields = {name: fields for name, fields in registry.items() if fields}

    source = "injected" if registered_fact_fields is not None else "configured" if configured and configured.strip() else "default"

    show_rollback_progress("fact_registry", {"source": source, "tools": len(fact_fields),
                                           "fields": sum(len(fields) for fields in fact_fields.values())})

    if services is None:
        raise ValueError("workflow services must be supplied by app.bootstrap")
    if rag_settings.enabled and rag_client is None:
        raise ValueError("enabled RAG requires an injected client")

    if max_rollbacks is not None and (type(max_rollbacks) is not int or max_rollbacks < 0):
        raise ValueError("max_rollbacks must be a non-negative integer")

    builder=StateGraph(State)

    events = persistence.checkpoint_store.event_store

    rag = RagRuntime(events, rag_client, rag_policy) if rag_settings.enabled else None

    rag_console = RagConsole(events, rag) if rag is not None else None

    print("RAG · 已启用" if rag is not None else "RAG · 未启用", flush=True)

    observer = ModelGateway(events)


    live_reasoning = {}
    live_by_thread = {}
    profiles = make_profiles(events=events, settings=settings, persistence=persistence, services=services,
                             rag=rag, rag_policy=rag_policy, live_reasoning=live_reasoning)
    recon_tools, exploit_tools, tool_sets, models, boundaries, stage_options, request_for, analysis_profile = profiles

    def tool_node(tools, *, legacy_knowledge=False, bounded_history=False):
        allowed_calls = None
        if bounded_history:
            allowed_calls = (
                lambda state: state.get("rag_control", {}).get("pending_tools", {}).get("allowed", [])
            ) if rag is not None else history_calls_allowed
        return make_tool_node(
            tools, events=events, recorder=persistence.event_bridge.recorder,
            allowed_calls=allowed_calls, knowledge_enabled=rag is not None,
            fallback=complete_legacy_knowledge_call if legacy_knowledge else None,
        )

    analysis_next, next_recon, next_exploit = make_routes(live_reasoning=live_reasoning, rag=rag)
    bounded_history_node = tool_node(tool_sets["analyze"], bounded_history=True)
    (context_analyze, analyze_tool, rag_prepare, rag_select, rag_material) = make_knowledge_nodes(
        analysis_profile=analysis_profile,
        boundaries=boundaries,
        bounded_history_node=bounded_history_node,
        persistence=persistence,
        rag=rag,
        rag_console=rag_console,
    )
    (model_node, display_tool_node) = make_execution_nodes(
        analysis_profile=analysis_profile,
        boundaries=boundaries,
        live_by_thread=live_by_thread,
        live_reasoning=live_reasoning,
        models=models,
        observer=observer,
        persistence=persistence,
        rag=rag,
        request_for=request_for,
        services=services,
        settings=settings,
        tool_sets=tool_sets,
    )
    (record_verify, snapshot_node) = make_progress_nodes(
        events=events,
        fact_fields=fact_fields,
        max_rollbacks=max_rollbacks,
        observer=observer,
        persistence=persistence,
        rag=rag,
        services=services,
        settings=settings,
        verify_node=verify_node,
    )
    rollback_prepare = make_rollback_node(
        analysis_profile=analysis_profile,
        events=events,
        observer=observer,
        persistence=persistence,
        rag=rag,
        request_for=request_for,
        services=services,
        settings=settings,
        stage_options=stage_options,
        tool_sets=tool_sets,
    )


    builder.add_node("context_recon", boundaries["recon"].invoke)

    builder.add_node("context_analyze", context_analyze)

    builder.add_node("context_exploit", boundaries["exploit"].invoke)

    builder.add_node("recon", model_node("recon", recon_node, fixed_next_node("recon_tool")))

    builder.add_node("analyze", model_node(
        "analyze", analyze_node, analysis_next,
    ))

    builder.add_node("exploit", model_node("exploit", exploit_node, fixed_next_node("exploit_tool")))

    builder.add_node("recon_tool", display_tool_node("recon_tool", tool_node(recon_tools), next_recon))

    builder.add_node("analyze_tool", analyze_tool)

    builder.add_node("rag_prepare", rag_prepare)

    builder.add_node("rag_select", rag_select)

    builder.add_node("rag_material", rag_material)

    builder.add_edge("rag_prepare", "context_analyze")

    builder.add_edge("rag_material", "context_analyze")

    builder.add_conditional_edges("rag_select", lambda state: (
        "rollback_prepare" if state.get("branch_control", {}).get("preparation") else "retry"
    ), {"rollback_prepare": "rollback_prepare", "retry": "retry"})

    builder.add_node("exploit_tool", display_tool_node(
        "exploit_tool", tool_node(exploit_tools, legacy_knowledge=True), next_exploit,
    ))

    builder.add_node("verify", record_verify)

    builder.add_node("snapshot", snapshot_node)

    builder.add_node("rollback_prepare", rollback_prepare)

    builder.add_node(
        "retry",
        wrap_function_node(
            node_name="retry",
            node=retry_node,
            persistence=persistence,
            next_node_resolver=(
                fixed_next_node("context_recon")
            )
        )
    )

    builder.add_edge("context_recon", "recon")

    builder.add_edge("context_analyze", "analyze")

    builder.add_edge("context_exploit", "exploit")

    builder.add_edge("recon","recon_tool")

    builder.add_conditional_edges(
        "recon_tool",next_recon,
        {"context_recon":"context_recon","context_analyze":"context_analyze"},
    )

    builder.add_conditional_edges("analyze", analysis_next,
        {node: node for node in ("analyze_tool", "context_analyze", "context_exploit", "retry", "rollback_prepare", "rag_select")})

    builder.add_conditional_edges("rollback_prepare", lambda state: (
        "context_analyze" if state.get("branch_control", {}).get("last_outcome") == "switched" else "retry"
    ), {"context_analyze": "context_analyze", "retry": "retry"})

    builder.add_edge("analyze_tool", "context_analyze")

    builder.add_edge("exploit", "exploit_tool")

    builder.add_conditional_edges(
        "exploit_tool", next_exploit,
        {"context_exploit": "context_exploit", "verify": "verify"},
    )

    builder.add_edge("verify", "snapshot")

    builder.add_conditional_edges(
        "snapshot", lambda state: "rag_prepare" if rag is not None and loop_router(state) != END else loop_router(state),
        {"context_analyze": "context_analyze", "rag_prepare": "rag_prepare", END:END},
    )

    builder.add_edge("retry", "context_recon")

    if entry_node in ("recon", "analyze", "exploit"):
        entry_node = "context_" + entry_node

    attach_trace(builder, TraceRecorder(events))
    return compile_from_entry(builder, entry_node=entry_node)
