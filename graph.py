import json
import re
from functools import partial
from types import SimpleNamespace

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END,StateGraph
from langgraph.prebuilt import ToolNode

from web_agent.state import State
from web_agent.tools.compress import FLAG_RE
from web_agent.debug_utils import log_model_call,log_tool_call,log_tool_results
from web_agent.context import build_context
from web_agent.context_runtime import ContextBoundary, ContextSettings, make_history_tool
from web_agent.node_wrappers import wrap_function_node,wrap_runnable_node
from web_agent.node_persistence import NodePersistence,fixed_next_node
from web_agent.execution import compile_from_entry
from web_agent.model_calls import ModelCallRecorder
from web_agent.input_count import model_input_counter

RECON_TIER=5
EXPLOIT_TIER=5
MAX_TIER=10

def _load_services(settings):
    # 延迟导入：本地图测试无需初始化模型、知识库或业务工具。
    from langchain.chat_models import init_chat_model
    from knowledge.store import KnowledgeStore
    from web_agent.deepseek_chat import DeepSeekToolChat
    from web_agent.tools.browser_tool import browser
    from web_agent.tools.code_exec import run_python_in_docker
    from web_agent.tools.dirsearch_scan import dirsearch_scan
    from web_agent.tools.http_request import http_request
    from web_agent.tools.raw_http_request import raw_http_request
    from web_agent.tools.source_reader import source_reader
    from web_agent.tools.port_scan import port_scan
    from web_agent.tools.sqlmap_scan import sqlmap_scan
    from web_agent.tools.knowledge_tool import knowledge_retrieve
    return SimpleNamespace(
        model=DeepSeekToolChat(model="deepseek-v4-flash", max_tokens=settings.output_reserve, max_retries=0),
        summarizer=init_chat_model(model="deepseek-v4-flash", max_tokens=settings.output_reserve, max_retries=0),
        knowledge=KnowledgeStore(),
        recon_tools=[http_request,dirsearch_scan,browser,port_scan],
        exploit_tools=[raw_http_request,http_request,source_reader,run_python_in_docker,browser,sqlmap_scan,knowledge_retrieve],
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

def _tool_ok(m)->bool:
    """从 ToolMessage 读 ok 字段。兼容 dict content（新工具）与字符串 content（旧消息）。"""
    c=m.content
    if isinstance(c,dict):
        return c.get("ok",True)
    if isinstance(c,str):
        return not c.startswith("[错误]")
    return True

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

def _build_query(state: State):
    words=[]
    for f in state["findings"][-5:]:
        s=str(f.get("summary",""))
        words+=[w for w in re.split(r"[\s,，。;；:：]+", s) if 2 <= len(w) <= 20]
    return " ".join(words[-15:])

#侦察节点
def recon_node(state: State, *, model):
    ctx=build_context(state)
    result = model.invoke(ctx)
    log_model_call("recon",result)
    print("="*56)
    log_tool_call(result)
    print("=" * 56)
    log_tool_results(state["messages"])
    print("=" * 56)
    print(">> recon:", result.content)
    print("=" * 56)
    return {"messages":[result],"recon_iteration":state["recon_iteration"]+1}

#侦察路由，
def recon_router(state: State):
    #若产生工具调用则进行循环直至llm不产生工具调用，及信息收集完毕
    if _last_model_requested_tools(state["messages"]) and state["recon_iteration"]<=RECON_TIER:
        return "recon"
    return "analyze"

#分析节点用于生成攻击计划
def analyze_context(state: State, *, knowledge):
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
    query=_build_query(state)
    hits = knowledge.recall(query, top_k=2) if query else []
    if hits:
        prompt += "\n[相关攻击经验]\n" + "\n\n".join(e.render() for e, _ in hits)
    return [*build_context(state), HumanMessage(content=prompt)]


def analyze_node(state: State, *, model, knowledge):
    result = model.invoke(analyze_context(state, knowledge=knowledge))
    log_model_call("analyze",result)
    if result.tool_calls:
        return {"messages": [result]}
    try:
        plan_text=json.dumps(json.loads(result.content),ensure_ascii=False,indent=2)
    except Exception:
        plan_text=result.content

    print(result.content)
    print("=" * 56)
    return {
        "attack_plan":plan_text,
        "findings": [{"stage": "analyze", "summary": plan_text}],  # 追加进 findings
        "messages": [result, SystemMessage(content=f"[攻击计划]\n{plan_text}\n请按此计划利用目标，过程中可灵活调整。")],
    }

#操作节点，用于实施攻击
def exploit_node(state: State, *, model):
    ctx=build_context(state)
    result=model.invoke(ctx)
    log_model_call("exploit",result)
    print("=" * 56)
    log_tool_call(result)
    print("=" * 56)
    log_tool_results(state["messages"])
    print("=" * 56)
    print(">> tool_calls:", [tc["name"] for tc in (result.tool_calls or [])])
    print("=" * 56)
    return {"messages":[result],"exploit_iteration":state["exploit_iteration"]+1}

#攻击路由
def exploit_router(state: State):
    errs=sum(1 for m in state["messages"][-3:] if m.type == "tool" and not _tool_ok(m))
    if errs>=2:
        return "exploit"
    #使用确定性程序去查找flag，但是可能会因为llm的幻觉而提前输出假flag而退出循环
    for m in state["messages"][-4:]:
        if _search_flag(m.content,FLAG_RE):
            return "verify"
    #工具调用循环直至llm不再产生工具调用，即llm调用完成
    if _last_model_requested_tools(state["messages"]) and state["exploit_iteration"]<=EXPLOIT_TIER:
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
    if flag:
        summary = f"[验证通过] 找到 flag: {flag}"
    else:
        summary = "[验证] 未找到 flag，最近状态:\n" + "\n".join(
            f"- {m.__class__.__name__}: {str(m.content)[:150]}" for m in state["messages"][-6:]
        )
    print("\n" + "=" * 50 + "\n" + summary + "\n" + "=" * 50)
    return {"success": bool(flag), "findings": [{"stage": "verify", "flag": flag or "none"}],"tier":state["tier"]+1}

def loop_router(state: State):
    if state["success"]!=True and state["tier"]<=MAX_TIER:
        return "retry"
    else:
        return END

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
        "messages": [SystemMessage(content=feedback)],  # add_messages 自动追加
    }

def verify_checkpoint_next(
        state: State,
)->str | None:
    route=loop_router(state)

    if route=="retry":
        return "retry"

    return None

def build_graph(
        *,
        persistence: NodePersistence,
        entry_node: str = "recon",
        settings: ContextSettings | None = None,
        services=None,
):
    settings = settings or ContextSettings.from_environment()
    services = services or _load_services(settings)
    builder=StateGraph(State)
    observer = ModelCallRecorder(persistence.checkpoint_store.event_store)
    history_tool = make_history_tool(persistence.checkpoint_store.event_store)
    recon_tools = [*services.recon_tools, history_tool]
    exploit_tools = [*services.exploit_tools, history_tool]
    analyze_tools = [history_tool]
    requests = {
        "recon": build_context,
        "analyze": partial(analyze_context, knowledge=services.knowledge),
        "exploit": build_context,
    }
    tool_sets = {"recon": recon_tools, "analyze": analyze_tools, "exploit": exploit_tools}
    models = {
        stage: services.model.bind_tools(
            tool_sets[stage], max_tokens=settings.output_reserve,
        # JSON 模式通过 extra_body 发送，避免 SDK parse 路径要求普通工具 strict=True。
        ).bind(**({"extra_body": {"response_format": {"type": "json_object"}}} if stage == "analyze" else {}))
        for stage in requests
    }
    boundaries = {
        stage: ContextBoundary(
            settings=settings, persistence=persistence, summarizer=services.summarizer,
            request_builder=requests[stage], tools=tool_sets[stage], stage=stage,
            extra={"response_format": {"type": "json_object"}} if stage == "analyze" else None,
            counter=model_input_counter(models[stage]),
        ) for stage in requests
    }

    def analysis_next(state):
        last = state["messages"][-1]
        return "analyze_tool" if getattr(last, "tool_calls", None) else "context_exploit"

    def next_recon(state):
        return "context_" + recon_router(state)

    def next_exploit(state):
        route = exploit_router(state)
        return "context_exploit" if route == "exploit" else route

    def model_node(stage, function, next_node):
        # Python 语法：闭包固定本节点依赖，模型和存储不再保存在跨任务全局变量中。
        def invoke(state: State, config: RunnableConfig):
            class CheckedModel:
                def invoke(self, messages):
                    measurement = boundaries[stage].check_actual_request(state, config, messages)
                    return observer.invoke(
                        call=lambda: models[stage].invoke(messages, config=config),
                        messages=messages, thread_id=config["configurable"]["thread_id"],
                        role="primary", stage=stage, epoch=state.get("epoch", 0),
                        summary_ref=state.get("summary_ref"),
                        model_name=getattr(services.model, "model_name", None),
                        max_output=settings.output_reserve, tools=tool_sets[stage],
                        extra=boundaries[stage].extra,
                        estimated_input=measurement.tokens,
                        input_count_method=measurement.method,
                        prefix_length=len(build_context(state)) - len(state["messages"]) + 2,
                    )

            update = function(state, model=CheckedModel())
            return persistence.commit(
                thread_id=config["configurable"]["thread_id"], node_name=stage,
                state_before=state, update=update, next_node_resolver=next_node,
            )
        return invoke

    builder.add_node("context_recon", boundaries["recon"].invoke)
    builder.add_node("context_analyze", boundaries["analyze"].invoke)
    builder.add_node("context_exploit", boundaries["exploit"].invoke)
    builder.add_node("recon", model_node("recon", recon_node, fixed_next_node("recon_tool")))
    builder.add_node("analyze", model_node(
        "analyze", partial(analyze_node, knowledge=services.knowledge), analysis_next,
    ))
    builder.add_node("exploit", model_node("exploit", exploit_node, fixed_next_node("exploit_tool")))
    builder.add_node("recon_tool", wrap_runnable_node(
        node_name="recon_tool", node=ToolNode(recon_tools), persistence=persistence,
        next_node_resolver=next_recon,
    ))
    builder.add_node("analyze_tool", wrap_runnable_node(
        node_name="analyze_tool", node=ToolNode(analyze_tools), persistence=persistence,
        next_node_resolver=fixed_next_node("context_analyze"),
    ))
    builder.add_node("exploit_tool", wrap_runnable_node(
        node_name="exploit_tool", node=ToolNode(exploit_tools), persistence=persistence,
        next_node_resolver=next_exploit,
    ))
    builder.add_node(
        "verify",
        wrap_function_node(
            node_name="verify",
            node=verify_node,
            persistence=persistence,
            next_node_resolver=(
                verify_checkpoint_next
            )
        )
    )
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
        {"analyze_tool": "analyze_tool", "context_exploit": "context_exploit"})
    builder.add_edge("analyze_tool", "context_analyze")
    builder.add_edge("exploit", "exploit_tool")
    builder.add_conditional_edges(
        "exploit_tool", next_exploit,
        {"context_exploit": "context_exploit", "verify": "verify"},
    )
    builder.add_conditional_edges(
        "verify", loop_router,
        {"retry": "retry",END:END},
    )
    builder.add_edge("retry", "context_recon")

    # 兼容旧恢复点：若将要执行模型，先经过新的调用前边界。
    if entry_node in boundaries:
        entry_node = "context_" + entry_node
    return compile_from_entry(builder, entry_node=entry_node)
