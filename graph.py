import json
import re

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END,START,StateGraph
from langgraph.prebuilt import ToolNode

from web_agent.state import State
from web_agent.tools.browser_tool import browser
from web_agent.tools.code_exec import run_python_in_docker
from web_agent.tools.dirsearch_scan import dirsearch_scan
from web_agent.tools.http_request import http_request
from web_agent.tools.raw_http_request import raw_http_request
from web_agent.tools.source_reader import source_reader
from web_agent.tools.compress import FLAG_RE
from web_agent.debug_utils import log_model_call,log_tool_call,log_tool_results
from web_agent.tools.port_scan import port_scan
from web_agent.tools.sqlmap_scan import sqlmap_scan
from web_agent.tools.knowledge_tool import knowledge_retrieve
from web_agent.context import build_context, should_rebuild, summarize_history, KEEP,_parse_summary
from web_agent.graph_event_bridge import NodeOutputRecorder
from web_agent.node_wrappers import wrap_function_node,wrap_runnable_node
from web_agent.node_persistence import NodePersistence,fixed_next_node
from knowledge.store import KnowledgeStore

_knowledge = KnowledgeStore()

RECON_TIER=4
EXPLOIT_TIER=4
MAX_TIER=3

RECON_TOOLS=[http_request,dirsearch_scan,browser,port_scan]
EXPLOIT_TOOLS=[raw_http_request,http_request,source_reader,run_python_in_docker,browser,sqlmap_scan,knowledge_retrieve]

load_dotenv()
_summarizer=init_chat_model(model="deepseek-v4-flash")
_model=init_chat_model(model='deepseek-v4-flash')
recon_model=_model.bind_tools(RECON_TOOLS)
exploit_model=_model.bind_tools(EXPLOIT_TOOLS)
analyzer=_model.bind(response_format={"type":"json_object"})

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

def _rebuild_context(state: State,last_input_tokens:int)->dict:
    """预估超阈值：压缩遥远消息进 summary（JSON），RemoveMessage 删除旧消息。"""
    if not should_rebuild(state,last_input_tokens):
        return {}
    msgs = state["messages"]
    cut=len(msgs)-KEEP
    if cut<=1:
        return {}
    old=msgs[1:cut]
    new_summary=summarize_history(old,state.get("summary",""),_summarizer)
    if not _parse_summary(new_summary):
        print("[重建] 摘要 JSON 解析失败，丢弃本次重建")
        return {}
    removes=[RemoveMessage(id=m.id) for m in old]
    print(f"[重建] epoch {state.get('epoch', 0)}->+1，压缩 {len(old)} 条")
    return {
        "summary": new_summary,
        "messages": removes,
        "epoch": state.get("epoch", 0)+1
    }








#侦察节点
def recon_node(state: State):
    ctx=build_context(state)
    result = recon_model.invoke(ctx)
    last_inp=log_model_call("recon",result)
    print("="*56)
    log_tool_call(result)
    print("=" * 56)
    log_tool_results(state["messages"])
    print("=" * 56)
    print(">> recon:", result.content)
    print("=" * 56)
    updates=_rebuild_context(state,last_inp)
    return {**updates,"messages":[result],"recon_iteration":state["recon_iteration"]+1}

#侦察路由，
def recon_router(state: State):
    #若产生工具调用则进行循环直至llm不产生工具调用，及信息收集完毕
    if _last_model_requested_tools(state["messages"]) and state["recon_iteration"]<=RECON_TIER:
        return "recon"
    return "analyze"

#分析节点用于生成攻击计划
def analyze_node(state: State):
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
    hits = _knowledge.recall(query, top_k=2) if query else []
    if hits:
        prompt += "\n[相关攻击经验]\n" + "\n\n".join(e.render() for e, _ in hits)
    result = analyzer.invoke(prompt)
    log_model_call("analyze",result)
    try:
        plan_text=json.dumps(json.loads(result.content),ensure_ascii=False,indent=2)
    except Exception:
        plan_text=result.content

    print(result.content)
    print("=" * 56)
    return {
        "attack_plan":plan_text,
        "findings": [{"stage": "analyze", "summary": plan_text}],  # 追加进 findings
        "messages": [SystemMessage(content=f"[攻击计划]\n{plan_text}\n请按此计划利用目标，过程中可灵活调整。")],
    }

#操作节点，用于实施攻击
def exploit_node(state: State):
    ctx=build_context(state)
    query = _build_query(state)
    updates={}
    if query:
        hits = _knowledge.recall(query, top_k=1)
        if hits:
            updates["messages"] = [SystemMessage(content="[相关经验]\n" + hits[0][0].render())]
    result=exploit_model.invoke(ctx)
    last_inp=log_model_call("exploit",result)
    print("=" * 56)
    log_tool_call(result)
    print("=" * 56)
    log_tool_results(state["messages"])
    print("=" * 56)
    print(">> tool_calls:", [tc["name"] for tc in (result.tool_calls or [])])
    print("=" * 56)
    updates.update(_rebuild_context(state,last_inp))
    return {**updates,"messages":[result],"exploit_iteration":state["exploit_iteration"]+1}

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
):
    builder=StateGraph(State)

    recon_tool_node=ToolNode(RECON_TOOLS)
    exploit_tool_node=ToolNode(EXPLOIT_TOOLS)

    #recon为分析决策节点，recon_tool为调用工具节点，将工具结果返回recon
    builder.add_node(
        "recon",
        wrap_function_node(
            node_name="recon",
            node=recon_node,
            persistence=persistence,
            next_node_resolver=(
                fixed_next_node("recon_tool")
            )
        )
    )
    builder.add_node(
        "recon_tool",
        wrap_runnable_node(
            node_name="recon_tool",
            node=recon_tool_node,
            persistence=persistence,
            next_node_resolver=recon_router,
        )
    )
    builder.add_node(
        "analyze",
        wrap_function_node(
            node_name="analyze",
            node=analyze_node,
            persistence=persistence,
            next_node_resolver=(
                fixed_next_node("exploit")
            )
        )
    )
    builder.add_node(
        "exploit",
        wrap_function_node(
            node_name="exploit",
            node=exploit_node,
            persistence=persistence,
            next_node_resolver=(
                fixed_next_node("exploit_tool")
            )
        )
    )
    builder.add_node(
        "exploit_tool",
        wrap_runnable_node(
            node_name="exploit_tool",
            node=exploit_tool_node,
            persistence=persistence,
            next_node_resolver=exploit_router,
        )
    )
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
                fixed_next_node("recon")
            )
        )
    )

    builder.add_edge(START,"recon")
    builder.add_edge("recon","recon_tool")
    builder.add_conditional_edges(
        "recon_tool",recon_router,
        {"recon":"recon","analyze":"analyze"},
    )
    builder.add_edge("analyze", "exploit")
    builder.add_edge("exploit", "exploit_tool")
    builder.add_conditional_edges(
        "exploit_tool", exploit_router,
        {"exploit": "exploit", "verify": "verify"},
    )
    builder.add_conditional_edges(
        "verify", loop_router,
        {"retry": "retry",END:END},
    )
    builder.add_edge("retry", "recon")

    return builder.compile(checkpointer=InMemorySaver())