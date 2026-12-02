"""控制台中的节点运行信息。"""

from langchain_core.messages import AIMessage, ToolMessage

from web_agent.observability.model_calls import normalize_usage
from web_agent.domain.tool_results import tool_failure_kind


def show_model_usage(message: AIMessage) -> None:
    usage = normalize_usage(message)
    counts = [
        f"{usage[key]:,}" if usage[key] is not None else "未知"
        for key in ("input_tokens", "output_tokens", "reasoning_tokens")
    ]
    rate = usage["cache_hit_rate"]
    hit_rate = f"{rate:.1%}" if rate is not None else "未知"
    print(
        f"  用量  输入 {counts[0]} · 输出 {counts[1]} · 推理 {counts[2]} token · 缓存命中率 {hit_rate}",
        flush=True,
    )


def show_model_reply(message: AIMessage) -> None:
    show_model_usage(message)
    reply = message.text
    if reply.strip():
        lines = reply.split("\n")
        print("\n".join([f"  回复  {lines[0]}", *(f"        {line}" for line in lines[1:])]), flush=True)


def show_tool_results(messages) -> None:
    for message in messages:
        if isinstance(message, ToolMessage):
            status = "失败" if tool_failure_kind(message) else "完成"
            print(f"  工具  {message.name or '未知工具'} · {status}", flush=True)
