"""Existing workflow policy, moved without changing its decisions."""
from web_agent.domain.state import State


RECON_TIER=5

EXPLOIT_TIER=3

MAX_TIER=10

MIN_ANALYSIS_ROUNDS = 2

MAX_ANALYSIS_ROUNDS = 5

ANALYSIS_HISTORY_LIMIT = 3


def _search_flag(obj,regex):
    """递归搜索 dict/list/str 中的 flag 模式。"""
    if isinstance(obj,str):
        return regex.search(obj)
    if isinstance(obj,dict):
        for v in obj.values():
            hit = _search_flag(v,regex)
            if hit:
                return hit
    if isinstance(obj,list):
        for v in obj:
            hit= _search_flag(v,regex)
            if hit:
                return hit
    return None


def _last_model_requested_tools(messages) -> bool:
    """从末尾向前找最近一条 AI 消息，判断模型是否请求了工具。
    用于"路由在工具节点之后"的结构：此时最后一条通常是 ToolMessage，
    "模型要不要继续"的信息在它前面的 AI 消息里。"""
    for m in reversed(messages):
        if m.type == "tool":
            continue                       # 跳过工具结果
        if m.type == "ai":
            return bool(getattr(m, "tool_calls", None))
        break                              # system/human 之前没有 AI → 视为不请求
    return False


def analysis_has_tools(state: State) -> bool:
    progress = state.get("round_progress", {})
    return (
        not progress.get("review_pending")
        and progress.get("history_calls", 0) < ANALYSIS_HISTORY_LIMIT
        and (progress.get("history_pending")
             or progress.get("analysis_rounds", 0) < MAX_ANALYSIS_ROUNDS - 1)
    )


def analysis_history_remaining(state: State) -> int:
    return max(0, ANALYSIS_HISTORY_LIMIT - state.get("round_progress", {}).get("history_calls", 0))


def history_calls_allowed(state: State):
    requested = (call["id"] for call in state["messages"][-1].tool_calls if call["name"] == "read_history")
    return list(requested)[:analysis_history_remaining(state)]
