"""
上下文前缀与请求投影。消息划分由 shared.message_groups 管理。
系统、题目原文固定在最前；一次 epoch 内摘要固定。
调用前预算由 context_runtime 管理，副模型压缩由 _context_compression 管理。
"""
from __future__ import annotations

import json
import hashlib

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from web_agent.shared.message_privacy import without_reasoning, without_unparsed_tool_calls
from web_agent.observability.trace import note_context, note_projection

SUMMARY_FIELDS = ("target_info", "attempts", "leads", "knowledge")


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
    组装：系统原文、题目原文、固定摘要及引用、追加消息。
    """
    msgs=state["messages"]
    ctx=list(msgs[:2])
    summary = _parse_summary(state.get("summary", ""))
    body = {
        field: summary[field]
        for field in SUMMARY_FIELDS
        if isinstance(summary.get(field), str)
    }
    if any(value.strip() for value in body.values()):
        # 正文中的换行由 JSON 转义，索引标签只由组装器生成。
        ctx.append(SystemMessage(content="[历史摘要正文]\n" + json.dumps(
            body, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )))
    summary_ref = state.get("summary_ref")
    if summary_ref is not None:
        # 历史归档依赖本模块的划分器，延迟导入其引用校验。
        from web_agent.domain.history import _reference

        try:
            reference = _reference(summary_ref)
        except ValueError:
            reference = None
        if reference is not None:
            ctx.append(SystemMessage(content="[历史摘要引用]\n" + json.dumps(
                reference.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )))
    ctx.extend(msgs[2:])
    closed = (state.get("branch_control") or {}).get("closed_branches", [])
    if closed:
        carried = False
        for message in msgs[2:]:
            if not (isinstance(message, HumanMessage) and (message.id or "").startswith("candidate-handoff:")):
                continue
            try:
                body = json.loads(message.content)
            except (TypeError, ValueError):
                continue
            existing = body.get("closed_branches", []) if isinstance(body, dict) else []
            if isinstance(existing, list) and all(item in existing for item in closed):
                carried = True
                break
        if not carried:
            content = json.dumps({"closed_branches": closed}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            identity = hashlib.sha256(content.encode("utf-8")).hexdigest()
            ctx.append(HumanMessage(id=f"closed-branches:{identity}", content=content))
    note_context(state, ctx)
    return ctx


def active_tool_call(messages):
    """The final completed tool batch still waiting for the model to read it."""
    index = len(messages) - 1
    while index >= 0 and isinstance(messages[index], ToolMessage):
        index -= 1
    if 0 <= index < len(messages) - 1 and isinstance(messages[index], AIMessage):
        return messages[index]
    return None


def primary_request(state, messages, live_reasoning):
    """Only the live tool batch travels as assistant/tool protocol messages."""
    active = active_tool_call(state["messages"])
    active_id = active.id if active is not None and active.id in live_reasoning else None
    projected = []
    active_calls = set()
    for message in messages:
        if isinstance(message, AIMessage):
            if active_id is not None and message.id == active_id:
                message = without_unparsed_tool_calls(message)
                active_calls = {call["id"] for call in message.tool_calls}
                projected.append(message.model_copy(update={"additional_kwargs": {
                    **message.additional_kwargs, "reasoning_content": live_reasoning[message.id],
                }}))
            else:
                record = {"reply": message.content}
                if message.tool_calls:
                    record["tool_requests"] = message.tool_calls
                projected.append(HumanMessage(id=message.id, content="[已记录的助手回复]\n" + json.dumps(
                    record, ensure_ascii=False, separators=(",", ":"),
                )))
        elif isinstance(message, ToolMessage):
            message = without_reasoning(message)
            if message.tool_call_id in active_calls:
                active_calls.remove(message.tool_call_id)
                projected.append(message)
            else:
                identity = json.dumps({"tool": message.name, "call_id": message.tool_call_id},
                                      ensure_ascii=False, separators=(",", ":"))
                body = message.content if isinstance(message.content, str) else json.dumps(
                    message.content, ensure_ascii=False, separators=(",", ":"),
                )
                if message.additional_kwargs.get("rag_kind") == "candidate":
                    projected.append(HumanMessage(id=message.id, content=body, additional_kwargs={
                        key: message.additional_kwargs[key] for key in
                        ("rag_kind", "rag_batch_event_id", "rag_shown_keys") if key in message.additional_kwargs
                    }))
                else:
                    projected.append(HumanMessage(id=message.id, content=f"[已记录的工具结果]\n{identity}\n{body}"))
        else:
            projected.append(message)
    note_projection(messages, projected)
    return projected

