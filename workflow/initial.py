"""Existing initial-state policy, moved unchanged."""
from langchain_core.messages import HumanMessage, SystemMessage
from web_agent.domain.state import State, make_initial_state


SYSTEM_PROMPT = """
你是 CTF Web 安全解题 Agent。工作流程：
1. recon 阶段：先抓首页源码/响应头，扫目录，用浏览器看页面——收集信息，不要急着攻击。
2. analyze 阶段：基于发现输出攻击计划。
3. exploit 阶段：按计划构造 payload 测试（用 raw_http_request 发你构造的请求），
   需要跑脚本用 run_python_in_docker，需要审计源码用 source_reader，需要页面交互用 browser。
4. 目标 flag 格式为 flag{...} 或 ctfshow{...}，一旦发现立即停止并报告。
只对授权目标操作。"""

def _make_initial_state(*, thread_id: str, target: str, tip: str) -> State:
    initial_messages = [
        SystemMessage(
            id=f"{thread_id}:initial-system",
            content=SYSTEM_PROMPT,
        ),
        HumanMessage(
            id=f"{thread_id}:initial-user",
            content=(
                f"目标: {target}，提示: {tip},"
                "请开始分析并尝试获取 flag。"
            ),
        ),
    ]
    return make_initial_state(
        target=target,
        goal="获取目标中的有效flag",
        messages=initial_messages,
    )
