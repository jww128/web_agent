"""
context.py —— 上下文管理器。
前缀不变量（缓存策略）：
  一轮 epoch 内，[base][summary 四节] 完全不变，只有尾部追加新消息
  → 每轮未命中的只有新增部分。
  重建时（预估 ≥ 窗口×80%）：LLM 输出结构化 summary，旧消息 RemoveMessage 删除。
"""
import json
from langchain_core.messages import SystemMessage
from langgraph.graph.message import RemoveMessage

CONTEXT_WINDOW=1000000
TRIGGER_RATIO=0.8
KEEP=12

SUMMARY_PROMPT = """
你是对话压缩器。把以下对话历史压缩成结构化摘要 JSON。
{"target_info": "目标画像：技术栈/端口/入口/指纹，100字内",
 "attempts": "已尝试的攻击及结果（防重复），200字内",
 "leads": "待验证线索/假设/下一步，100字内",
 "knowledge": "使用过的攻击知识/经验要点，100字内"}

规则：
- 增量合并：已有摘要中仍有效的信息保留，与新增内容合并
- 只输出 JSON，不要任何其他文字

{"已有摘要：" + existing_summary if existing_summary else "（无已有摘要）"}

新对话内容：
{content}
"""

def _parse_summary(raw:str)->dict:
    """summary JSON → dict；解析失败返回空（保守，不污染前缀）。"""
    if not raw:
        return {}
    try:
        d=json.loads(raw)
        return d if isinstance(d,dict) else {}
    except Exception:
        return {}

def build_context(state)->list:
    """
    组装：稳定前缀（base + summary 四节）+ 追加区（messages[1:]）。
    """
    msgs=state["messages"]
    ctx=[msgs[0]]#锚点固定为system prompt
    s=_parse_summary(state.get("summary",""))
    if s.get("target_info"):
        ctx.append(SystemMessage(content=f"[目标画像]\n{s['target_info']}"))
    if s.get("attempts"):
        ctx.append(SystemMessage(content=f"[已尝试]\n{s['attempts']}"))
    if s.get("leads"):
        ctx.append(SystemMessage(content=f"[待办线索]\n{s['leads']}"))
    if s.get("knowledge"):
        ctx.append(SystemMessage(content=f"[知识沉淀]\n{s['knowledge']}"))
    ctx.extend(msgs[1:])
    return ctx

def summarize_history(old_messages,existing_summary,model)->str:
    """
    增量总结：返回结构化 JSON 字符串。
    """
    content_lines=[]
    for m in old_messages:
        if m.type=="tool":
            c=m.content
            if isinstance(c,dict):
                content_lines.append(f"[tool {c.get('tool')}] {str(c.get('data'))[:300]}")
            else:
                content_lines.append(f"[tool] {str(c)[:300]}")
        else:
            content_lines.append(f"[{m.type}] {str(m.content)[:200]}")
    content="\n".join(content_lines)

    prompt=SUMMARY_PROMPT.format(
        existing_summary=existing_summary,
        content=content,
    )
    return model.invoke(prompt).content

def should_rebuild(state,last_input_tokens:int)->bool:
    return last_input_tokens>=CONTEXT_WINDOW*TRIGGER_RATIO