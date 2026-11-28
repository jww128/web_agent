import json

from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolInvocationError

from web_agent.shared.json_bounds import clip_text


RESULT_LIMIT = 8192


def tool_result(tool: str, data: dict, *, kind: str | None = None, error: str = "") -> dict:
    detail = clip_text(error, 480)
    result = {"ok": kind is None, "tool": tool, "data": data, "error": detail}
    if kind is not None:
        result["error_kind"] = kind
    if detail != error:
        data["truncated"] = True
    return result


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
