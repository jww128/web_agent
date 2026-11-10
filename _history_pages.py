"""Model-facing pages for a history reference, independent of archive storage."""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, ToolMessage

from web_agent._history_archive import _HistoryArchiveStore, _HistoryReference
from web_agent.tools.result import bounded_rows, clip_text, json_bytes, tool_result

_CURSOR = re.compile(r"([0-9]{1,10}):([0-9]{1,10})")
_TOOL = "read_history"
_TEXT_BUDGET = 5400


def _text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def render_page(
    archives: _HistoryArchiveStore, thread_id: str, reference: _HistoryReference,
    cursor: str | None,
) -> tuple[dict, _HistoryReference | None]:
    if cursor is None:
        part, offset = 0, 0
    elif match := _CURSOR.fullmatch(cursor):
        part, offset = map(int, match.groups())
    else:
        return _failure("invalid_cursor", "分页游标无效")
    if json_bytes(reference.to_dict()) > 1024:
        return _failure("invalid_reference", "历史引用过长")

    primary = archives.read_available(thread_id=thread_id, reference=reference)
    if primary.message is None:
        return _failure("history_unavailable", "当前任务中找不到可读取的历史原文")
    message = primary.message
    parts = []
    group_unavailable = False
    if isinstance(message, AIMessage) and primary.reference == reference:
        reasoning = message.additional_kwargs.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            parts.append(("reasoning", primary.reference, reasoning))
        if message.content:
            parts.append(("reply", primary.reference, _text(message.content)))
        if message.tool_calls:
            parts.append(("tool_requests", primary.reference, _text(message.tool_calls)))
            try:
                group = archives.tool_group(thread_id, reference, message)
                parts.extend(("tool_output", item, None) for item in group)
            except (OSError, LookupError, ValueError, TypeError):
                group_unavailable = True
        if not parts:
            parts.append(("reply", primary.reference, ""))
    else:
        section = "tool_output" if isinstance(message, ToolMessage) or reference != primary.reference else "message"
        parts.append((section, primary.reference, _text(message.content)))
    if primary.sources:
        parts.append(("references", primary.reference, primary.sources))

    if part >= len(parts):
        return _failure("invalid_cursor", "分页游标超出历史范围")
    section, selected, value = parts[part]
    if json_bytes(selected.to_dict()) > 1024:
        return _failure("invalid_reference", "当前页的历史引用过长")

    data = {"section": section, "reference": selected.to_dict(), "offset": offset}
    anchor = primary.reference
    if group_unavailable:
        data["tool_group_unavailable"] = True
    if section == "references":
        if offset >= len(value):
            return _failure("invalid_cursor", "分页游标超出引用范围")
        refs = [item.to_dict() for item in value[offset:offset + 24]]
        shown = bounded_rows(refs, _TEXT_BUDGET)
        if not shown:
            return _failure("invalid_reference", "当前页的来源引用过长")
        data["references"] = shown
        next_offset = offset + len(shown)
    else:
        if value is None:
            archived = archives.read_available(thread_id=thread_id, reference=selected)
            if archived.message is None:
                if offset:
                    return _failure("history_unavailable", "当前页的工具结果不可读取")
                data["unavailable"] = True
                value = ""
            else:
                selected = archived.reference
                if json_bytes(selected.to_dict()) > 1024:
                    return _failure("invalid_reference", "当前页的历史引用过长")
                data["reference"] = selected.to_dict()
                anchor = selected
                value = _text(archived.message.content)
        if offset and offset >= len(value):
            return _failure("invalid_cursor", "分页游标超出原文范围")
        shown = clip_text(value[offset:], _TEXT_BUDGET)
        data["text"] = shown
        next_offset = offset + len(shown)
    if next_offset < len(value):
        data["next_cursor"] = f"{part}:{next_offset}"
    elif part + 1 < len(parts):
        data["next_cursor"] = f"{part + 1}:0"
    return tool_result(_TOOL, data), anchor


def _failure(kind: str, error: str) -> tuple[dict, None]:
    return tool_result(_TOOL, {}, kind=kind, error=error), None
