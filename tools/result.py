import json

from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolInvocationError


RESULT_LIMIT = 8192


def json_bytes(value) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def clip_text(text: str, limit: int) -> str:
    """Fit a text field including JSON escapes and UTF-8 bytes."""
    text = text[:limit].encode("utf-8", errors="replace").decode("utf-8")
    if json_bytes(text) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if json_bytes(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def tool_result(tool: str, data: dict, *, kind: str | None = None, error: str = "") -> dict:
    detail = clip_text(error, 480)
    result = {"ok": kind is None, "tool": tool, "data": data, "error": detail}
    if kind is not None:
        result["error_kind"] = kind
    if detail != error:
        data["truncated"] = True
    return result


def bounded_rows(rows, limit: int) -> list:
    """Take whole rows in the priority order chosen by the calling tool."""
    selected = []
    size = 2  # JSON list brackets
    for row in rows:
        cost = json_bytes(row) + (2 if selected else 0)
        if size + cost > limit:
            break
        size += cost
        selected.append(row)
    return selected


def compact_invocation_error(exc: ToolInvocationError) -> str:
    """Return validation categories and field names without echoing arguments."""
    details = exc.filtered_errors
    if details is None:
        details = exc.source.errors(include_input=False, include_context=False, include_url=False)
    fields = [
        ".".join(map(str, item["loc"])) + " " + item["type"]
        for item in details[:5]
    ]
    diagnostic = "参数校验失败" + (f"（{'；'.join(fields)}）" if fields else "")
    return json.dumps(tool_result(exc.tool_name, {}, kind="invalid_argument", error=diagnostic),
                      ensure_ascii=False)


def tool_failure_kind(message: ToolMessage) -> str | None:
    """Interpret tool metadata and both current and legacy result bodies."""
    content = message.content
    failed_status = message.status == "error"
    if isinstance(content, str):
        if content.startswith("[错误]"):
            return "legacy_error"
        if failed_status and content.startswith("Error: ") and " is not a valid tool" in content:
            return "tool_unavailable"
        if failed_status and content.startswith("Error invoking tool "):
            return "invalid_argument"
        if content.lstrip().startswith("{"):
            try:
                content = json.loads(content)
            except (ValueError, RecursionError):
                pass
    if isinstance(content, dict) and content.get("ok") is False:
        kind = content.get("error_kind")
        return kind if isinstance(kind, str) and kind else "tool_failed"
    return "tool_error" if failed_status else None
