from __future__ import annotations

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


# ============================================================
# 基础记录类型
# ============================================================

FactKind = Literal[
    "observation",   # 工具直接观察到，但还没有完全验证
    "verified",      # 已由工具或确定性规则确认
    "negative",      # 已确认某条路线不成立
    "hypothesis",    # LLM 推断，尚未验证
]

FactSource = Literal[
    "tool",
    "llm",
    "human",
    "system",
]

IntentStatus = Literal[
    "open",
    "running",
    "concluded",
    "cancelled",
]

AttemptResult = Literal[
    "pending",
    "success",
    "blocked",
    "no_effect",
    "error",
]


class Fact(TypedDict):
    """
    一条可追溯的任务事实。

    设计原则：
    - Fact 创建后不修改；
    - 判断发生变化时创建新 Fact；
    - hypothesis 不能被当成 verified 使用。
    """

    id: str
    kind: FactKind
    summary: str

    source: FactSource
    evidence_refs: list[str]
    confidence: float

    stage: str
    created_at: str

    # 新 Fact 可以声明替代旧 Fact，但不修改旧 Fact。
    supersedes: list[str]
    observation_key: NotRequired[str]
    observation_value_hash: NotRequired[str]


class Intent(TypedDict):
    """
    一个独立、可验证的探索方向。

    Intent 可以更新状态，所以它和不可变 Fact 使用不同的 reducer。
    """

    id: str
    from_fact_ids: list[str]
    description: str

    status: IntentStatus
    topic: str
    technique: str

    priority: float
    owner: str

    result_fact_id: str | None
    attempt_count: int

    created_by: Literal[
        "reason",
        "human",
        "fallback",
        "rag",
        "system",
    ]

    created_at: str
    updated_at: str


class Attempt(TypedDict):
    """
    一次实际执行过的动作。

    与 Fact 的区别：
    - Attempt 表示做了什么；
    - Fact 表示由此确认了什么。
    """

    id: str
    intent_id: str | None

    action: str
    target: str
    parameters: dict

    result: AttemptResult
    evidence_refs: list[str]
    error: str

    started_at: str
    finished_at: str | None


class EnvironmentFact(TypedDict):
    """
    一个环境字段及其证据。

    environment 不直接写：
        {"dbms": "mysql"}

    而是写成带来源的信息，防止 LLM 推断污染硬过滤。
    """

    value: object
    source: FactSource
    evidence_refs: list[str]
    confidence: float
    verified: bool
    updated_at: str


class Hint(TypedDict):
    id: str
    content: str
    creator: str
    created_at: str


# ============================================================
# LangGraph reducer
# ============================================================

def merge_immutable_records(
    current: dict | None,
    updates: dict | None,
) -> dict:
    """
    合并不可变记录，例如 Fact 和 Hint。

    同一个 ID：
    - 内容完全相同：视为重试产生的幂等写入；
    - 内容不同：拒绝覆盖，防止历史事实被静默篡改。
    """

    merged = dict(current or {})

    for record_id, record in (updates or {}).items():
        existing = merged.get(record_id)

        if existing is not None and existing != record:
            raise ValueError(
                f"immutable record conflict: {record_id}"
            )

        merged[record_id] = record

    return merged


def merge_mutable_records(
    current: dict | None,
    updates: dict | None,
) -> dict:
    """
    合并允许更新的记录，例如 Intent 和 Attempt。

    节点可以只提交变化字段：
        {"i001": {"status": "running"}}

    reducer 会保留该 Intent 之前的其他字段。
    """

    merged = dict(current or {})

    for record_id, patch in (updates or {}).items():
        previous = merged.get(record_id, {})

        merged[record_id] = {
            **previous,
            **patch,
        }

    return merged


def merge_environment(
    current: dict | None,
    updates: dict | None,
) -> dict:
    """
    合并环境事实。

    第一阶段只负责合并。
    下一阶段再增加：
    - verified 不能被 hypothesis 覆盖；
    - 证据优先级；
    - 冲突记录。
    """

    return {
        **(current or {}),
        **(updates or {}),
    }


# ============================================================
# Agent State
# ============================================================

class RoundRecord(TypedDict):
    tier: int
    outcome: Literal["completed", "success", "limit"]
    preceding_recon_entries: int
    analysis_entries: int
    analysis_rounds: int
    history_calls: int
    plan_valid: bool | None
    exploit_entries: int
    review_entries: int


class RoundProgress(TypedDict, total=False):
    resource_entries: int
    analysis_entries: int
    analysis_rounds: int
    history_calls: int
    history_pending: bool
    plan_valid: bool
    review_pending: bool
    review_entries: int
    pending_record: RoundRecord


class State(TypedDict, total=False):
    # -------------------- 任务身份 --------------------

    target: str
    goal: str
    success: bool

    # 当前执行阶段。
    stage: Literal[
        "bootstrap",
        "recon",
        "reason",
        "exploit",
        "verify",
        "finished",
    ]

    # -------------------- 对话区 --------------------

    # messages 只是模型运行上下文，不是长期事实真源。
    messages: Annotated[list[AnyMessage], add_messages]

    # 当前摘要正文供上下文组装使用；引用指向不可变摘要版本。
    summary: str
    summary_ref: dict[str, str] | None
    context_control: dict

    # 上下文重建次数。
    epoch: int

    # RAG stores only operation/version references here; full records stay archived.
    rag_context: dict
    rag_control: dict

    # -------------------- Blackboard --------------------

    facts: Annotated[
        dict[str, Fact],
        merge_immutable_records,
    ]
    fact_scan_sequence: int
    fact_scan_status: Literal["scanned", "disabled", "unknown"]
    fact_scan_stats: dict[str, int]

    intents: Annotated[
        dict[str, Intent],
        merge_mutable_records,
    ]

    attempts: Annotated[
        dict[str, Attempt],
        merge_mutable_records,
    ]

    environment: Annotated[
        dict[str, EnvironmentFact],
        merge_environment,
    ]

    hints: Annotated[
        dict[str, Hint],
        merge_immutable_records,
    ]

    current_intent_id: str | None

    # 每当 Fact/Intent/Hint 发生有效变化时增加。
    graph_revision: int

    # 上次 Reason 处理到了哪个版本。
    last_reason_revision: int

    # 连续没有产生有效新 Fact 的次数。
    stall_count: int
    branch_control: dict

    # -------------------- 当前旧版兼容字段 --------------------

    # 暂时保留，避免一次改动导致现有 graph.py 无法运行。
    tier: int
    recon_iteration: int
    exploit_iteration: int
    round_progress: RoundProgress
    round_records: list[RoundRecord]

    findings: Annotated[
        list[dict],
        operator.add,
    ]

    attack_plan: str


def make_initial_state(
    *,
    target: str,
    goal: str,
    messages: list[AnyMessage],
) -> State:
    """
    统一创建初始 State。

    不建议在 main.py 中手写大字典，因为以后增加字段时
    很容易忘记同步默认值。
    """

    return {
        "target": target,
        "goal": goal,
        "success": False,
        "stage": "bootstrap",

        "messages": messages,
        "summary": "",
        "summary_ref": None,
        "context_control": {},
        "epoch": 0,
        "rag_context": {},
        "rag_control": {},

        "facts": {},
        "intents": {},
        "attempts": {},
        "environment": {},
        "hints": {},

        "current_intent_id": None,

        "graph_revision": 0,
        "last_reason_revision": -1,
        "stall_count": 0,
        "branch_control": {},

        # 旧版兼容字段
        "tier": 0,
        "recon_iteration": 0,
        "exploit_iteration": 0,
        "round_progress": {},
        "round_records": [],
        "findings": [],
        "attack_plan": "",
    }
