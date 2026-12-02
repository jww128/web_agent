"""Existing workflow policy, moved without changing its decisions."""
from langgraph.graph import END
from web_agent.context.builders import active_tool_call
from web_agent.domain.state import State
from web_agent.tools.packs.web.response_projection import FLAG_RE
from web_agent.workflow.policy import (
    EXPLOIT_TIER,
    MAX_ANALYSIS_ROUNDS,
    MAX_TIER,
    MIN_ANALYSIS_ROUNDS,
    RECON_TIER,
    _last_model_requested_tools,
    _search_flag,
)


def recon_router(state: State):
    #若产生工具调用则进行循环直至llm不产生工具调用，及信息收集完毕
    if _last_model_requested_tools(state["messages"]) and state["recon_iteration"] < RECON_TIER:
        return "recon"
    return "analyze"


def exploit_router(state: State):
    #使用确定性程序去查找flag，但是可能会因为llm的幻觉而提前输出假flag而退出循环
    for m in state["messages"][-4:]:
        if _search_flag(m.content,FLAG_RE):
            return "verify"
    #工具调用循环直至llm不再产生工具调用，即llm调用完成
    if _last_model_requested_tools(state["messages"]) and state["exploit_iteration"] < EXPLOIT_TIER:
        return "exploit"
    return "verify"


def loop_router(state: State):
    if state["success"]!=True and state["tier"]<=MAX_TIER:
        return "context_analyze"
    else:
        return END


def snapshot_checkpoint_next(
        state: State,
)->str | None:
    route = loop_router(state)
    return None if route == END else route




def make_routes(*, live_reasoning, rag):
    def analysis_next(state):
        progress = state.get("round_progress", {})
        if progress.get("review_entries"):
            if rag is not None:
                return "rag_select"
            return "rollback_prepare" if state.get("branch_control", {}).get("preparation") else "retry"
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "analyze_tool"
        rounds = progress.get("analysis_rounds", 0)
        if rounds >= MAX_ANALYSIS_ROUNDS or (rounds >= MIN_ANALYSIS_ROUNDS and progress.get("plan_valid")):
            return "context_exploit"
        return "context_analyze"


    def next_recon(state):
        return "context_" + recon_router(state)


    def next_exploit(state):
        route = exploit_router(state)
        if route == "verify" and (active := active_tool_call(state["messages"])):
            live_reasoning.pop(active.id, None)
        return "context_exploit" if route == "exploit" else route

    return (analysis_next, next_recon, next_exploit)
