import json

from langgraph.prebuilt.tool_node import ToolInvocationError

from web_agent.domain.tool_results import tool_result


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
