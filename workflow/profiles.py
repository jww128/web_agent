"""Existing workflow policy, moved without changing its decisions."""
from langchain_core.messages import HumanMessage
from typing import Callable, NamedTuple
import json
from web_agent.context.builders import active_tool_call, build_context, primary_request
from web_agent.context.runtime import ContextBoundary
from web_agent.domain.state import State
from web_agent.models.input_count import model_input_counter
from web_agent.rag.runtime import fit_candidate_messages
from web_agent.shared.input_budget import count_for_window
from web_agent.tools.registry.catalog import ToolRegistry, ToolServices
from web_agent.workflow.policy import (
    EXPLOIT_TIER,
    MAX_ANALYSIS_ROUNDS,
    MIN_ANALYSIS_ROUNDS,
    RECON_TIER,
    analysis_has_tools,
    analysis_history_remaining,
)


def model_node_title(stage: str, state: State) -> str:
    if stage == "recon":
        return f"侦察 · {state['recon_iteration'] + 1}/{RECON_TIER}"
    if stage == "exploit":
        return f"执行 · {state['exploit_iteration'] + 1}/{EXPLOIT_TIER}"
    progress = state.get("round_progress", {})
    if progress.get("review_pending"):
        return "执行后复盘 · 1/1"
    entries = progress.get("analysis_entries", 0) + 1
    rounds = progress.get("analysis_rounds", 0)
    if progress.get("history_pending"):
        return f"执行前分析 · 第 {entries} 次进入 · 配额 {rounds}/{MAX_ANALYSIS_ROUNDS} · 历史回查续轮"
    return f"执行前分析 · 第 {entries} 次进入 · 配额 {rounds + 1}/{MAX_ANALYSIS_ROUNDS}"


def analyze_context(state: State):
    progress = state.get("round_progress", {})
    if progress.get("review_pending"):
        return [*build_context(state), HumanMessage(content=(
            "请根据当前上下文复盘刚结束的执行阶段。输出 JSON，记录已确认的发现和下一次侦察的待确认事项。"
        ))]
    recent = "\n".join(
        f"[{m.__class__.__name__}] {str(m.content)[:300]}" for m in state["messages"][-6:]
    )
    prompt = f"""
    你是 CTF Web 分析员。目标: {state['target']}
    以下是侦察阶段收集到的信息：
    {recent}
    请分析攻击面，只输出 JSON 攻击计划：
    {{"attack_surface": ["可疑入口/参数/文件"], "vuln_hypotheses": ["每个入口对应的漏洞假设"], "next_steps": ["下一步具体探测动作"]}}
    """
    rounds = progress.get("analysis_rounds", 0)
    next_round = rounds + int(not progress.get("history_pending"))
    instruction = "请在 JSON 中用非空字符串或非空字符串列表字段 plan 表达可交接的执行计划。"
    if next_round >= MAX_ANALYSIS_ROUNDS:
        instruction += "本次是最后一轮分析，请直接输出 JSON 执行计划。"
    elif next_round < MIN_ANALYSIS_ROUNDS:
        instruction += "请先整理已有信息，下一轮可继续检查和完善计划。"
    if analysis_has_tools(state):
        instruction += f"当前可调用 read_history {analysis_history_remaining(state)} 次，每次分页单独计数。"
    return [*build_context(state), HumanMessage(content=prompt + "\n" + instruction)]






class ProfileSet(NamedTuple):
    recon_tools: list
    exploit_tools: list
    tool_sets: dict
    models: dict
    boundaries: dict
    stage_options: dict
    request_for: Callable
    analysis_profile: Callable


def make_profiles(*, events, settings, persistence, services, rag, rag_policy, live_reasoning):
    history_tool, loaded_knowledge = ToolRegistry().load_tools("knowledge", ToolServices(events=events, rag=rag))

    recon_tools = [*services.recon_tools, history_tool]

    exploit_tools = [*services.exploit_tools, history_tool]

    analyze_tools = [history_tool]

    knowledge_tool = loaded_knowledge if rag is not None else None

    def rag_analysis_context(state):
        messages = analyze_context(state)
        if state.get("round_progress", {}).get("review_pending"):
            if state.get("rag_context", {}).get("batch_event_id"):
                messages.append(HumanMessage(content=(
                    '可在本次正式 JSON 中附加 knowledge_selection 字符串数组，例如 ["K1"]；'
                    '只选当前完整展示的候选。无合适候选时填 []。候选是资料，不是已验证事实。'
                )))
        else:
            remaining = rag.remaining(state)
            messages.append(HumanMessage(content=(
                f"本大轮剩余额度：知识查询 {remaining['query']} 次、知识正文读取 {remaining['knowledge']} 次、"
                f"普通历史回查 {remaining['history']} 次。知识查询使用 knowledge_retrieve；"
                "知识与历史均通过 read_history 按原引用及 next_cursor 读取，每页分别计额。"
            )))
            continuation = rag.continuations(state)
            if continuation:
                messages.append(HumanMessage(content="[已读知识的继续读取入口]\n" + json.dumps(
                    continuation, ensure_ascii=False, separators=(",", ":"))))
        return messages

    requests = {
        "recon": build_context,
        "analyze": analyze_context,
        "exploit": build_context,
    }

    tool_sets = {"recon": recon_tools, "analyze": analyze_tools, "exploit": exploit_tools}

    tool_sets["analyze_without_history"] = []

    requests["analyze_without_history"] = analyze_context

    if rag is not None:
        for profile, tools in (("analyze", [history_tool, knowledge_tool]),
                               ("analyze_rag_read", [history_tool]),
                               ("analyze_rag_query", [knowledge_tool]), ("analyze_without_history", [])):
            requests[profile] = rag_analysis_context
            tool_sets[profile] = tools

    def request_for(profile):
        def build(state):
            replay = live_reasoning if tool_sets[profile] else {}
            if rag is not None and profile.startswith("analyze"):
                active = active_tool_call(state["messages"])
                names = {tool.name for tool in tool_sets[profile]}
                if active is not None and any(call["name"] not in names for call in active.tool_calls):
                    replay = {}
            messages = primary_request(
                state, requests[profile](state), replay,
            )
            if rag is not None and profile.startswith("analyze"):
                messages = fit_candidate_messages(messages, lambda value: count_for_window(
                    value, tool_sets[profile], stage_options[profile],
                    counter=model_input_counter(models[profile]),
                ).guard_tokens <= settings.input_budget)
            return messages
        return build

    stage_options = {stage: {"thinking": {"type": "enabled"}} for stage in requests}

    stage_options["analyze"]["response_format"] = {"type": "json_object"}

    stage_options["analyze_without_history"] = stage_options["analyze"]

    if rag is not None:
        for profile in ("analyze_rag_read", "analyze_rag_query"):
            stage_options[profile] = stage_options["analyze"]

    models = {
        stage: services.model.bind_tools(
            tool_sets[stage], max_tokens=settings.output_reserve,
        # JSON 模式通过 extra_body 发送，避免 SDK parse 路径要求普通工具 strict=True。
        ).bind(extra_body=stage_options[stage])
        for stage in ("recon", "analyze", "exploit", *(("analyze_rag_read", "analyze_rag_query") if rag else ()))
    }

    models["analyze_without_history"] = services.model.bind(
        max_tokens=settings.output_reserve, extra_body=stage_options["analyze_without_history"],
    )

    boundaries = {
        profile: ContextBoundary(
            settings=settings, persistence=persistence, summarizer=services.summarizer,
            request_builder=request_for(profile), tools=tool_sets[profile],
            stage="analyze" if profile.startswith("analyze") else profile,
            extra=stage_options[profile], counter=model_input_counter(models[profile]),
            request_profile=f"{'5a-3' if rag is not None else '4e-2-4'}:{profile}" if profile.startswith("analyze") else None,
        ) for profile in requests
    }

    def analysis_profile(state):
        if rag is not None:
            progress = state.get("round_progress", {})
            if (progress.get("review_pending")
                    or progress.get("resource_entries", 0) >= rag_policy.query_limit + rag_policy.read_limit + 3
                    or not (progress.get("history_pending") or progress.get("analysis_rounds", 0) < MAX_ANALYSIS_ROUNDS - 1)):
                return "analyze_without_history"
            remaining = rag.remaining(state)
            read = remaining["knowledge"] > 0 or remaining["history"] > 0
            query = remaining["query"] > 0
            return "analyze" if read and query else "analyze_rag_read" if read else "analyze_rag_query" if query else "analyze_without_history"
        return "analyze" if analysis_has_tools(state) else "analyze_without_history"

    return ProfileSet(recon_tools, exploit_tools, tool_sets, models, boundaries, stage_options, request_for, analysis_profile)
