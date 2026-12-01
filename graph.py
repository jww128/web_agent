import json
import os
from collections.abc import Mapping
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_from_dict
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END,StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from web_agent.domain.state import RoundRecord, State
from web_agent.runtime.facts import collect_committed_facts
from web_agent.tools.compress import FLAG_RE
from web_agent.debug_utils import show_model_reply, show_model_usage, show_tool_results
from web_agent.observability.rollback_console import show_rollback_progress
from web_agent.context.builders import active_tool_call, build_context, primary_request
from web_agent.storage.events import EventType
from web_agent.shared.message_privacy import without_reasoning, without_unparsed_tool_calls
from web_agent.context.runtime import ContextBoundary, make_history_tool
from web_agent.context.errors import ContextBudgetExceeded
from web_agent.context.settings import ContextSettings
from web_agent.shared.input_budget import count_for_window
from web_agent.runtime.node_wrappers import wrap_function_node,wrap_runnable_node
from web_agent.runtime.node_persistence import NodePersistence,fixed_next_node
from web_agent.runtime.execution import compile_from_entry
from web_agent.model_calls import ModelCallRecorder
from web_agent.input_count import model_input_counter
from web_agent.runtime.snapshots.review import (
    SNAPSHOT_REVIEW_EXTRA, SNAPSHOT_REVIEW_INSTRUCTION, record_snapshot_review,
)
from web_agent.tools.knowledge_tool import complete_legacy_knowledge_call
from web_agent.tools.knowledge_tool import make_knowledge_tool
from web_agent.rag.client import RagClient, RagSettings
from web_agent.rag.runtime import RagPolicy, RagRuntime, displayed_keys, fit_candidate_messages
from web_agent.observability.rag_console import RagConsole
from web_agent.tools.result import compact_invocation_error
from web_agent.context.compression import SUMMARY_EXTRA
from web_agent.context.summary_batches import SummaryBatchError
from web_agent.runtime.rollback.batches import BranchSummaryBatcher
from web_agent.runtime.rollback.runtime import (
    prepare_rollback, replacement_update, settle_round, summary_input, summary_instruction,
)
from web_agent.domain.fact_fields import configured_fact_fields

RECON_TIER=5
EXPLOIT_TIER=3
MAX_TIER=10
MIN_ANALYSIS_ROUNDS = 2
MAX_ANALYSIS_ROUNDS = 5
ANALYSIS_HISTORY_LIMIT = 3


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


def _load_services(settings):
    # 延迟导入：本地图测试无需初始化模型、知识库或业务工具。
    from langchain.chat_models import init_chat_model
    from web_agent.deepseek_chat import DeepSeekToolChat
    from web_agent.tools.browser_tool import browser
    from web_agent.tools.code_exec import run_python_in_docker
    from web_agent.tools.dirsearch_scan import dirsearch_scan
    from web_agent.tools.http_request import http_request
    from web_agent.tools.raw_http_request import raw_http_request
    from web_agent.tools.source_reader import source_reader
    from web_agent.tools.port_scan import port_scan
    from web_agent.tools.sqlmap_scan import sqlmap_scan
    return SimpleNamespace(
        model=DeepSeekToolChat(model="deepseek-v4-flash", max_tokens=settings.output_reserve, max_retries=0),
        summarizer=init_chat_model(model="deepseek-flash", model_provider="deepseek",
                                  max_tokens=settings.summary_output_limit, max_retries=0,
                                  extra_body=SUMMARY_EXTRA),
        recon_tools=[http_request,dirsearch_scan,browser,port_scan],
        exploit_tools=[raw_http_request,http_request,source_reader,run_python_in_docker,browser,sqlmap_scan],
    )

def _search_flag(obj,regex):
    """递归搜索 dict/list/str 中的 flag 模式。"""
    if isinstance(obj,str):
        return regex.search(obj)
    if isinstance(obj,dict):
        for v in obj.values():
            hit = _search_flag(v,regex)
            if hit:
                return hit
    if isinstance(obj,list):
        for v in obj:
            hit= _search_flag(v,regex)
            if hit:
                return hit
    return None

def _last_model_requested_tools(messages) -> bool:
    """从末尾向前找最近一条 AI 消息，判断模型是否请求了工具。
    用于"路由在工具节点之后"的结构：此时最后一条通常是 ToolMessage，
    "模型要不要继续"的信息在它前面的 AI 消息里。"""
    for m in reversed(messages):
        if m.type == "tool":
            continue                       # 跳过工具结果
        if m.type == "ai":
            return bool(getattr(m, "tool_calls", None))
        break                              # system/human 之前没有 AI → 视为不请求
    return False

#侦察节点
def recon_node(state: State, *, model):
    ctx=build_context(state)
    result = model.invoke(ctx)
    return {"messages": [result], "recon_iteration": state["recon_iteration"] + 1}

#侦察路由，
def recon_router(state: State):
    #若产生工具调用则进行循环直至llm不产生工具调用，及信息收集完毕
    if _last_model_requested_tools(state["messages"]) and state["recon_iteration"] < RECON_TIER:
        return "recon"
    return "analyze"

#分析节点用于生成攻击计划
def analysis_has_tools(state: State) -> bool:
    progress = state.get("round_progress", {})
    return (
        not progress.get("review_pending")
        and progress.get("history_calls", 0) < ANALYSIS_HISTORY_LIMIT
        and (progress.get("history_pending")
             or progress.get("analysis_rounds", 0) < MAX_ANALYSIS_ROUNDS - 1)
    )


def analysis_history_remaining(state: State) -> int:
    return max(0, ANALYSIS_HISTORY_LIMIT - state.get("round_progress", {}).get("history_calls", 0))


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


def analyze_node(state: State, *, model, available_tools=None):
    result = model.invoke(analyze_context(state))
    progress = dict(state.get("round_progress", {}))
    has_tools = analysis_has_tools(state) if available_tools is None else bool(available_tools)
    accepted_names = {"read_history"} if available_tools is None else set(available_tools)
    if result.tool_calls and (
        not has_tools or not any(call["name"] in accepted_names for call in result.tool_calls)
    ):
        # 工具未开放时只保留正式回复，避免留下没有对应结果的工具消息组。
        result = AIMessage(id=result.id, content=result.content, usage_metadata=result.usage_metadata)
    if progress.pop("review_pending", False):
        progress["review_entries"] = 1
        return {"messages": [result], "round_progress": progress}

    update = {"messages": [result], "round_progress": progress}
    if not progress.get("analysis_entries"):
        update["attack_plan"] = ""
    progress["analysis_entries"] = progress.get("analysis_entries", 0) + 1
    if not progress.pop("history_pending", False):
        progress["analysis_rounds"] = progress.get("analysis_rounds", 0) + 1
    progress["plan_valid"] = False
    if result.tool_calls:
        return update
    try:
        payload = json.loads(result.content)
    except (TypeError, ValueError):
        payload = None
    plan = payload.get("plan") if isinstance(payload, dict) else None
    progress["plan_valid"] = (
        isinstance(plan, str) and bool(plan.strip())
        or isinstance(plan, list) and bool(plan)
        and all(isinstance(item, str) and item.strip() for item in plan)
    )
    if not progress["plan_valid"] or progress["analysis_rounds"] < MIN_ANALYSIS_ROUNDS:
        return update

    plan_text = json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "attack_plan":plan_text,
        "findings": [{"stage": "analyze", "summary": plan_text}],  # 追加进 findings
        "messages": [result, SystemMessage(content=f"[攻击计划]\n{plan_text}\n请按此计划利用目标，过程中可灵活调整。")],
        "round_progress": progress,
    }

#操作节点，用于实施攻击
def exploit_node(state: State, *, model):
    ctx=build_context(state)
    result=model.invoke(ctx)
    return {"messages":[result],"exploit_iteration":state["exploit_iteration"]+1}

#攻击路由
def exploit_router(state: State):
    #使用确定性程序去查找flag，但是可能会因为llm的幻觉而提前输出假flag而退出循环
    for m in state["messages"][-4:]:
        if _search_flag(m.content,FLAG_RE):
            return "verify"
    #工具调用循环直至llm不再产生工具调用，即llm调用完成
    if _last_model_requested_tools(state["messages"]) and state["exploit_iteration"] < EXPLOIT_TIER:
        return "exploit"
    return "verify"

#验证节点
def verify_node(state: State):
    flag=None
    for m in state["messages"]:
        hit=_search_flag(m.content,FLAG_RE)
        if hit:
            flag=hit.group(0)
            break
    tier = state["tier"] + 1
    update = {
        "success": bool(flag),
        "findings": [{"stage": "verify", "flag": flag or "none"}],
        "tier": tier,
    }
    if not flag and tier <= MAX_TIER:
        update["round_progress"] = {**state.get("round_progress", {}), "review_pending": True}
        summary = "未通过 · 即将复盘"
    else:
        record = round_record(state, tier=tier, outcome="success" if flag else "limit")
        update["round_records"] = [*state.get("round_records", []), record]
        summary = f"通过 · {flag}" if flag else "未通过 · 已达大轮上限"
    print(f"\n校验 · {summary}", flush=True)
    return update

def loop_router(state: State):
    if state["success"]!=True and state["tier"]<=MAX_TIER:
        return "context_analyze"
    else:
        return END

def round_record(state: State, *, tier, outcome) -> RoundRecord:
    progress = state.get("round_progress", {})
    return {
        "tier": tier,
        "outcome": outcome,
        "preceding_recon_entries": state["recon_iteration"],
        "analysis_entries": progress.get("analysis_entries", 0),
        "analysis_rounds": progress.get("analysis_rounds", 0),
        "history_calls": progress.get("history_calls", 0),
        "plan_valid": progress.get("plan_valid"),
        "exploit_entries": state["exploit_iteration"],
        "review_entries": progress.get("review_entries", 0),
    }


def retry_node(state: State):
    """状态更新节点，新一轮开始前：重置小循环计数器 + 注入上轮失败反馈。"""
    feedback = (
            f"[第 {state['tier'] + 1} 轮] 上一轮未拿到 flag。请改变策略，不要重复无效操作。"
            f"上轮过程要点：\n" + "\n".join(
        f"- {m.__class__.__name__}: {str(m.content)[:150]}" for m in state["messages"][-6:]
    )
    )
    return {
        "recon_iteration": 0,  # 重置：新一轮重新计
        "exploit_iteration": 0,  # 重置
        "round_progress": {"pending_record": round_record(state, tier=state["tier"], outcome="completed")},
        "messages": [SystemMessage(content=feedback)],  # add_messages 自动追加
    }

def snapshot_checkpoint_next(
        state: State,
)->str | None:
    route = loop_router(state)
    return None if route == END else route


def history_calls_allowed(state: State):
    requested = (call["id"] for call in state["messages"][-1].tool_calls if call["name"] == "read_history")
    return list(requested)[:analysis_history_remaining(state)]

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
    services = services or _load_services(settings)
    if max_rollbacks is not None and (type(max_rollbacks) is not int or max_rollbacks < 0):
        raise ValueError("max_rollbacks must be a non-negative integer")
    builder=StateGraph(State)
    events = persistence.checkpoint_store.event_store
    rag = RagRuntime(events, rag_client or RagClient(rag_settings), rag_policy) if rag_settings.enabled else None
    rag_console = RagConsole(events, rag) if rag is not None else None
    print("RAG · 已启用" if rag is not None else "RAG · 未启用", flush=True)
    observer = ModelCallRecorder(events)
    history_tool = make_history_tool(events)
    live_reasoning = {}
    live_by_thread = {}
    recon_tools = [*services.recon_tools, history_tool]
    exploit_tools = [*services.exploit_tools, history_tool]
    analyze_tools = [history_tool]
    knowledge_tool = make_knowledge_tool(rag) if rag is not None else None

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

    def tool_node(tools, *, legacy_knowledge=False, bounded_history=False):
        def resume_result(request, execute):
            call = request.tool_call
            allowed = (request.state.get("rag_control", {}).get("pending_tools", {}).get("allowed", [])
                       if rag is not None else history_calls_allowed(request.state)) if bounded_history else []
            if bounded_history and (call["name"] not in ("read_history", "knowledge_retrieve")
                                    or call["id"] not in allowed):
                return ToolMessage(
                    content="该工具未开放或历史回查配额已用完。",
                    name=call["name"], tool_call_id=call["id"], status="error",
                )
            thread_id = request.runtime.config["configurable"]["thread_id"]
            event = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"tool-result:{call['id']}")
            if event is not None:
                if event.event_type != EventType.TOOL_RESULT or event.metadata["tool_name"] != call["name"]:
                    raise ValueError("已记录的工具结果与待处理调用不一致")
                following = events.iter_events(thread_id, start_sequence=event.sequence + 1,
                                               end_sequence=event.sequence + 1)
                snapshot = next(following, None)
                if (snapshot is not None and snapshot.event_type == EventType.MESSAGE_SNAPSHOT
                        and snapshot.metadata.get("message_id") == event.metadata["message_id"]):
                    saved = messages_from_dict([events.load_content(snapshot)])[0]
                    if isinstance(saved, ToolMessage) and saved.tool_call_id == call["id"]:
                        return persistence.event_bridge.recorder.prepare_message(thread_id=thread_id, message=saved)
                content = events.load_content(event)
                metadata = {}
                if call["name"] == "read_history" and isinstance(content, dict) and "history_reference" in content:
                    metadata, content = content, ""
                if rag is not None and call["name"] == "knowledge_retrieve":
                    try:
                        data = json.loads(content)["data"] if isinstance(content, str) else content["data"]
                        metadata.update(rag_kind="candidate", rag_batch_event_id=data["batch_event_id"],
                                        rag_shown_keys=[item["key"] for item in data["hits"]])
                    except (KeyError, ValueError, TypeError):
                        pass
                return ToolMessage(
                    id=event.metadata["message_id"], name=call["name"], tool_call_id=call["id"],
                    content=content, additional_kwargs=metadata,
                    status=event.metadata.get("message_status") or (
                        "error" if event.metadata.get("status") == "error" else "success"
                    ),
                )
            if legacy_knowledge:
                return complete_legacy_knowledge_call(request, execute)
            return execute(request)
        return ToolNode(tools, handle_tool_errors=compact_invocation_error, wrap_tool_call=resume_result)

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

    bounded_history_node = tool_node(tool_sets["analyze"], bounded_history=True)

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

    def next_recon(state):
        return "context_" + recon_router(state)

    def next_exploit(state):
        route = exploit_router(state)
        if route == "verify" and (active := active_tool_call(state["messages"])):
            live_reasoning.pop(active.id, None)
        return "context_exploit" if route == "exploit" else route

    def model_node(stage, function, next_node):
        # Python 语法：闭包固定本节点依赖，模型和存储不再保存在跨任务全局变量中。
        def invoke(state: State, config: RunnableConfig):
            thread_id = config["configurable"]["thread_id"]
            entry_update = {}
            if stage == "recon" and (pending := state.get("round_progress", {}).get("pending_record")):
                # 大轮在下一次侦察真正进入时完成，即使这次模型调用随后失败。
                entry_update = persistence.commit(
                    thread_id=thread_id, node_name="recon_entry", state_before=state,
                    update={"round_records": [*state.get("round_records", []), pending], "round_progress": {}},
                    next_node_resolver=fixed_next_node("recon"),
                )
                state = {**state, **entry_update}
                print(f"\n已完成大轮 {pending['tier']}/{MAX_TIER}", flush=True)
            print(f"\n{model_node_title(stage, state)}", flush=True)
            profile = analysis_profile(state) if stage == "analyze" else stage
            boundary = boundaries[profile]
            pending_reasoning = None
            actual_shown = []
            class CheckedModel:
                def invoke(self, messages):
                    nonlocal pending_reasoning, actual_shown
                    messages = request_for(profile)(state) if rag is not None and stage == "analyze" else primary_request(
                        state, messages, live_reasoning if tool_sets[profile] else {})
                    if rag is not None and stage == "analyze":
                        actual_shown = displayed_keys(messages, state.get("rag_context", {}).get("batch_event_id"))
                    measurement = boundary.check_actual_request(state, config, messages)
                    response = observer.invoke(
                        call=lambda: models[profile].invoke(messages, config=config),
                        messages=messages, thread_id=config["configurable"]["thread_id"],
                        role="primary", stage=stage, epoch=state.get("epoch", 0),
                        summary_ref=state.get("summary_ref"),
                        model_name=getattr(services.model, "model_name", None),
                        max_output=settings.output_reserve, tools=tool_sets[profile],
                        extra=boundary.extra,
                        estimated_input=measurement.tokens,
                        input_count_method=measurement.method,
                        prefix_length=len(build_context(state)) - len(state["messages"]) + 2,
                    )
                    old_id = live_by_thread.pop(thread_id, None)
                    live_reasoning.pop(old_id, None)
                    if isinstance(response, AIMessage) and response.tool_calls:
                        pending_reasoning = response.additional_kwargs.get("reasoning_content")
                    return without_reasoning(without_unparsed_tool_calls(response))

            if rag is not None and stage == "analyze":
                update = function(state, model=CheckedModel(), available_tools=[tool.name for tool in tool_sets[profile]])
                if state.get("round_progress", {}).get("review_pending"):
                    update["rag_context"] = {**state.get("rag_context", {}), "displayed_keys": actual_shown}
            else:
                update = function(state, model=CheckedModel())
            committed = persistence.commit(
                thread_id=config["configurable"]["thread_id"], node_name=stage,
                state_before=state, update=update, next_node_resolver=next_node,
            )
            response = next(message for message in committed["messages"] if isinstance(message, AIMessage))
            show_model_reply(response)
            if response.tool_calls and isinstance(pending_reasoning, str):
                live_reasoning[response.id] = pending_reasoning
                live_by_thread[thread_id] = response.id
            return {**entry_update, **committed}
        return invoke

    def display_tool_node(node_name, runnable, next_node):
        commit_tools = wrap_runnable_node(
            node_name=node_name, node=runnable, persistence=persistence, next_node_resolver=next_node,
        )

        def invoke(state: State, config: RunnableConfig):
            update = commit_tools(state, config)
            show_tool_results(update.get("messages", ()))
            return update

        return invoke

    def record_verify(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        update = verify_node(state)
        update["fact_scan_stats"] = {}
        if not fact_fields:
            update["fact_scan_status"] = "disabled"
        else:
            source = persistence.checkpoint_store.load_latest(thread_id=thread_id)
            if source is not None and source.next_node == "verify":
                update["facts"] = collect_committed_facts(
                    events, thread_id=thread_id, checkpoint_event_id=source.event_id,
                    after_sequence=source.state.get("fact_scan_sequence", 0), registered_fields=fact_fields,
                    diagnostics=update["fact_scan_stats"],
                )
                update["fact_scan_sequence"] = source.sequence
                update["fact_scan_status"] = "scanned"
            else:
                update["fact_scan_status"] = "unknown"
        committed = persistence.commit(
            thread_id=thread_id, node_name="verify", state_before=state, update=update,
            next_node_resolver=fixed_next_node("snapshot"), round_snapshot_pending=True,
        )
        show_rollback_progress("fact_scan", {"status": update["fact_scan_status"], **update["fact_scan_stats"]})
        return committed

    def snapshot_node(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        checkpoint = persistence.checkpoint_store.load_latest(thread_id=thread_id)
        if checkpoint is None or checkpoint.next_node != "snapshot":
            raise ValueError("snapshot node requires a committed round checkpoint")
        snapshot = persistence.checkpoint_store.ensure_round_snapshot(
            thread_id=thread_id, checkpoint_event_id=checkpoint.event_id,
        )
        if snapshot is None:
            raise ValueError("round checkpoint has no pending snapshot")
        snapshot_payload = events.load_content(snapshot)
        show_rollback_progress("snapshot_saved", {
            "round": snapshot_payload["round"], "snapshot_id": snapshot.event_id,
            "facts": len(snapshot_payload["fact_ids"]),
        })

        def evaluate(request):
            show_rollback_progress("snapshot_review_started", {})
            model = services.model.bind(max_tokens=settings.output_reserve, extra_body=SNAPSHOT_REVIEW_EXTRA)
            messages = [
                SystemMessage(content=SNAPSHOT_REVIEW_INSTRUCTION),
                HumanMessage(content=json.dumps(request, ensure_ascii=False)),
            ]
            measured = count_for_window(messages, extra=SNAPSHOT_REVIEW_EXTRA, counter=model_input_counter(model))
            if measured.guard_tokens > settings.input_budget:
                raise ContextBudgetExceeded("快照评估输入超出预算")
            response = observer.invoke(
                call=lambda: model.invoke(messages, config=config),
                messages=messages, thread_id=thread_id, role="primary", stage="snapshot_review",
                epoch=state.get("epoch", 0), model_name=getattr(services.model, "model_name", None),
                max_output=settings.output_reserve, extra=SNAPSHOT_REVIEW_EXTRA, prefix_length=1,
                estimated_input=measured.tokens, input_count_method=measured.method,
            )
            show_model_usage(response)
            return response

        if loop_router(state) != END:
            record_snapshot_review(events, snapshot, checkpoint.state.get("facts", {}), evaluate)
        reviewed = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"snapshot-review:{snapshot.event_id}")
        if reviewed is not None:
            show_rollback_progress("snapshot_review", {"record": events.load_content(reviewed)})
        else:
            reason = "终止轮" if loop_router(state) == END else "有效事实集合未变化"
            show_rollback_progress("snapshot_review_skipped", {"reason": reason})
        update = settle_round(events, state, checkpoint, snapshot,
                              can_continue=loop_router(state) != END, max_rollbacks=max_rollbacks)
        return persistence.commit(
            thread_id=thread_id, node_name="snapshot", state_before=state, update=update,
            next_node_resolver=lambda value: (
                "rag_prepare" if rag is not None and snapshot_checkpoint_next(value) is not None
                else snapshot_checkpoint_next(value)
            ),
        )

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

    def rollback_prepare(state: State, config: RunnableConfig):
        from langchain_core.messages import convert_to_openai_messages
        from langchain_core.utils.function_calling import convert_to_openai_tool
        thread_id = config["configurable"]["thread_id"]

        def invoke_secondary(messages, stage):
            measured = count_for_window(messages, extra=SUMMARY_EXTRA)
            if measured.guard_tokens > settings.summary_input_limit:
                if stage == "branch_summary":
                    raise SummaryBatchError("summary_input_too_large")
                raise ContextBudgetExceeded("分支整理输入超出预算")
            model = services.summarizer
            if callable(getattr(model, "bind", None)):
                model = model.bind(max_tokens=settings.summary_output_limit, extra_body=SUMMARY_EXTRA)
            response = observer.invoke(
                call=lambda: model.invoke(messages), messages=messages, thread_id=thread_id,
                role="secondary", stage=stage, epoch=state.get("epoch", 0),
                max_output=settings.summary_output_limit, extra=SUMMARY_EXTRA,
                estimated_input=measured.tokens, input_count_method=measured.method,
            )
            show_model_usage(response)
            return response

        def evaluate(descriptor):
            supplied = getattr(services, "branch_summary_evaluator", None)
            if supplied is not None:
                return supplied(descriptor)
            payload = summary_input(events, thread_id, descriptor)
            return invoke_secondary([SystemMessage(content=summary_instruction()),
                                     HumanMessage(content=json.dumps(payload, ensure_ascii=False))], "branch_summary")

        def compress(handoff, mode):
            supplied = getattr(services, "handoff_compressor", None)
            if supplied is not None:
                return supplied(handoff, mode)
            instruction = (
                "Shorten each handoff text while retaining all fact_ids and event_ids in its section. "
                "Return the same JSON sections overview, attempts and open_questions. "
                "Preserve every nonempty section. Compression mode: " + mode
            )
            return invoke_secondary([SystemMessage(content=instruction),
                                     HumanMessage(content=json.dumps(handoff, ensure_ascii=False))], "handoff_" + mode)

        def request_builder(messages):
            prepared = {**state, "messages": messages, "summary": "", "summary_ref": None, "round_progress": {}}
            if rag is not None:
                prepared.update(rag_context={}, rag_control={"quota": state.get("rag_control", {}).get("quota", {})})
            profile = analysis_profile(prepared)
            outgoing = request_for(profile)(prepared)
            schemas = [convert_to_openai_tool(tool) for tool in tool_sets[profile]]
            serialize = getattr(services.model, "_get_request_payload", None)
            if callable(serialize):
                return serialize(outgoing, tools=schemas, max_tokens=settings.output_reserve,
                                 extra_body=stage_options[profile])
            return {"messages": convert_to_openai_messages(outgoing), "tools": schemas,
                    "max_tokens": settings.output_reserve, "extra_body": stage_options[profile]}

        def branch_request(payload):
            return [SystemMessage(content=summary_instruction() +
                " Merge existing_summary with these records into the same complete JSON structure. "
                "text_span identifies complete ordered fragments of the same source event; "
                "message_group identifies related messages. Preserve earlier citations and environment history."),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, sort_keys=True))]

        summary_batcher = BranchSummaryBatcher(
            payload=lambda scope: summary_input(events, thread_id, scope), make_request=branch_request,
            measure=lambda messages: count_for_window(messages, extra=SUMMARY_EXTRA),
            invoke=lambda messages: invoke_secondary(messages, "branch_summary"),
            input_limit=settings.summary_input_limit, output_limit=settings.summary_output_limit,
            model_name=getattr(services.summarizer, "model_name", type(services.summarizer).__name__),
        ) if getattr(services, "branch_summary_evaluator", None) is None else None
        prepared = prepare_rollback(events, state, thread_id=thread_id, input_budget=settings.input_budget,
                                    evaluate=evaluate, request_builder=request_builder, compress=compress,
                                    summary_batcher=summary_batcher)
        if prepared.ok:
            update = replacement_update(state, prepared)
            update["round_records"] = [*state.get("round_records", []), round_record(state, tier=state["tier"], outcome="completed")]
            source = events.get_event(state["branch_control"]["preparation"]["checkpoint_event_id"])
            update["branch_control"]["start_sequence"] = source.sequence + 1
            next_node = "context_analyze"
        else:
            control = {**state["branch_control"], "preparation": None, "last_outcome": prepared.reason}
            update = {"branch_control": control}
            next_node = "retry"
        if prepared.ok:
            show_rollback_progress("commit_started", {})
        try:
            committed = persistence.commit(thread_id=thread_id, node_name="rollback_prepare", state_before=state,
                                           update=update, next_node_resolver=fixed_next_node(next_node))
        except Exception as exc:
            show_rollback_progress("commit_failed", {"error_type": type(exc).__name__})
            raise
        if prepared.ok:
            show_rollback_progress("committed", {
                "old_branch": state["branch_control"]["branch_id"],
                "new_branch": update["branch_control"]["branch_id"],
                "count": update["branch_control"]["rollback_count"],
            })
        else:
            show_rollback_progress("cancelled", {"reason": prepared.reason})
        return committed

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

    # 兼容旧恢复点：若将要执行模型，先经过新的调用前边界。
    if entry_node in ("recon", "analyze", "exploit"):
        entry_node = "context_" + entry_node
    return compile_from_entry(builder, entry_node=entry_node)
