import json

from langgraph.prebuilt.tool_node import ToolInvocationError

from web_agent.domain.tool_results import tool_result


def compact_invocation_error(exc: ToolInvocationError) -> str:
    """Return validation categories and field names without echoing arguments."""
    # ToolNode's wrapper path can route an execution exception here as well.
    # Preserve that failure instead of masking it as a validation error.
    if not isinstance(exc, ToolInvocationError):
        raise exc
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
