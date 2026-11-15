"""Project messages without persisting provider reasoning text."""

import json

from langchain_core.messages import AIMessage, ToolMessage


def without_unparsed_tool_calls(message):
    """Keep parsed calls and discard the SDK's raw and unparseable call fields."""
    if not isinstance(message, AIMessage):
        return message
    if not message.invalid_tool_calls and "tool_calls" not in message.additional_kwargs:
        return message
    extra = {key: value for key, value in message.additional_kwargs.items() if key != "tool_calls"}
    return message.model_copy(update={"additional_kwargs": extra, "invalid_tool_calls": []})


def without_reasoning(message):
    if isinstance(message, AIMessage) and "reasoning_content" in message.additional_kwargs:
        extra = {key: value for key, value in message.additional_kwargs.items()
                 if key != "reasoning_content"}
        return message.model_copy(update={"additional_kwargs": extra})
    if isinstance(message, ToolMessage) and message.name == "read_history" and isinstance(message.content, str):
        content = without_history_reasoning(message.content)
        if content != message.content:
            return message.model_copy(update={"content": content})
    return message


def without_history_reasoning(content: str) -> str:
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return content
    if not isinstance(payload, dict):
        return content
    data = payload.get("data")
    if isinstance(data, dict) and data.get("section") in {"reasoning", "tool_requests"}:
        payload["data"] = {"reference": data.get("reference"), "restart_from_first_page": True}
        return json.dumps(payload, ensure_ascii=False)

    related = payload.get("关联资料")
    items = [payload.get("主体消息"), *(related if isinstance(related, list) else [])]
    changed = False
    for item in items:
        original = item.get("原文") if isinstance(item, dict) else None
        if isinstance(original, dict) and original.get("type") == "ai":
            fields = original.get("data")
            extra = fields.get("additional_kwargs") if isinstance(fields, dict) else None
            if isinstance(extra, dict) and "reasoning_content" in extra:
                extra.pop("reasoning_content")
                changed = True
    return json.dumps(payload, ensure_ascii=False) if changed else content
