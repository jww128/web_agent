"""
context.py —— 上下文管理器。
前缀不变量（缓存策略）：
  一轮 epoch 内，[base][summary 四节] 完全不变，只有尾部追加新消息
  → 每轮未命中的只有新增部分。
  重建时（预估 ≥ 窗口×80%）：LLM 输出结构化 summary，旧消息 RemoveMessage 删除。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    BaseMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import RemoveMessage

CONTEXT_WINDOW=1000000
TRIGGER_RATIO=0.8
KEEP=12

@dataclass(frozen=True, slots=True)
class _MessagePartition:
    """当前窗口的内部划分计划；消息 ID 不是数据库事件引用。

    这里只保存字符串元组，不持有可变消息对象。固定区与近期区可用于后续
    构建运行窗口，待归档区仍需由后续流程绑定原文引用并完成持久化。
    """

    prefix_ids: tuple[str, ...]
    recent_ids: tuple[str, ...]
    archive_ids: tuple[str, ...]

    @property
    def retained_ids(self) -> tuple[str, ...]:
        # Python 语法：property 提供只读派生属性；元组相加不会修改原值。
        return self.prefix_ids + self.recent_ids


def _plan_message_partition(
    messages: Sequence[BaseMessage],
    *,
    keep_recent: int = KEEP,
) -> _MessagePartition:
    """只划分已完成合并的 State.messages，不修改、摘要或删除消息。

    输入以初始 SystemMessage、初始 HumanMessage 开头，两者固定保留。
    其余消息中至少保留末尾 keep_recent 条；切分位置落入调用关联组时，
    向前扩展到发起消息。多个结果可乱序返回，尚未完成的组只允许在末尾。

    消息必须具有唯一且非空的 ID。更新指令、流式片段、孤立结果及交错的
    未完成调用均拒绝处理，避免猜测缺失数据。计划仅适用于本次输入窗口。
    """
    if type(keep_recent) is not int:
        raise TypeError("keep_recent must be an int")
    if keep_recent < 1:
        raise ValueError("keep_recent must be positive")
    if not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence")

    # 仅固定序列成员，不复制或重写消息内容，也不分配新的消息 ID。
    window = tuple(messages)
    ids: list[str] = []
    seen: set[str] = set()
    for message in window:
        if not isinstance(message, BaseMessage):
            raise TypeError("messages contains a non-message")
        if isinstance(message, (RemoveMessage, BaseMessageChunk)):
            raise TypeError("planner requires complete messages, not updates or chunks")
        if not isinstance(message, (SystemMessage, HumanMessage, AIMessage, ToolMessage)):
            raise TypeError(f"unsupported message type: {type(message).__name__}")
        message_id = message.id
        if not isinstance(message_id, str) or not message_id:
            raise ValueError("every message must have a non-empty id")
        if message_id in seen:
            raise ValueError(f"duplicate message id: {message_id}")
        seen.add(message_id)
        ids.append(message_id)

    if (
        len(window) < 2
        or not isinstance(window[0], SystemMessage)
        or not isinstance(window[1], HumanMessage)
    ):
        raise ValueError("initial system and task messages must form the prefix")

    # 固定前两条不占用近期配额，短窗口则完整保留。
    cut = max(2, len(window) - keep_recent)
    group_start: int | None = None
    pending: set[str] = set()

    for index in range(2, len(window)):
        message = window[index]
        if pending:
            if not isinstance(message, ToolMessage):
                raise ValueError("unfinished tool call must be followed by its results")
            if message.tool_call_id not in pending:
                raise ValueError("unexpected or duplicate tool result")
            pending.remove(message.tool_call_id)
            if not pending:
                # 组的索引区间为 [group_start, index + 1)。
                if group_start is not None and group_start < cut <= index:
                    cut = group_start
                group_start = None
        elif isinstance(message, ToolMessage):
            raise ValueError("tool result has no matching call")
        elif isinstance(message, AIMessage) and message.tool_calls:
            call_ids = [call.get("id") for call in message.tool_calls]
            if any(not isinstance(call_id, str) or not call_id for call_id in call_ids):
                raise ValueError("every tool call must have a non-empty id")
            if len(set(call_ids)) != len(call_ids):
                raise ValueError("duplicate tool call id in one message")
            # 经运行时校验后，过滤表达式也让静态类型检查器识别 set[str]。
            pending = {call_id for call_id in call_ids if isinstance(call_id, str)}
            group_start = index

    if group_start is not None:
        # 末尾未完成组整体留在近期区；待结果返回后再重新生成计划。
        cut = min(cut, group_start)

    # Python 语法：切片保留输入顺序；三个区互不重叠且覆盖全部消息。
    return _MessagePartition(
        prefix_ids=tuple(ids[:2]),
        recent_ids=tuple(ids[cut:]),
        archive_ids=tuple(ids[2:cut]),
    )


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
