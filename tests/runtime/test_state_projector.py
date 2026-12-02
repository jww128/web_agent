import pytest

from langchain_core.messages import HumanMessage

from web_agent.domain.state import make_initial_state
from web_agent.runtime.state_projector import StateProjector


def make_state():
    """
    每个测试都创建全新的 State，避免测试之间共享可变数据。
    """

    return make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )


def make_fact(
    *,
    fact_id: str,
    summary: str,
) -> dict:
    """
    创建完整 Fact 测试数据。

    使用辅助函数可以减少测试里的重复字典，
    同时保证每条 Fact 都具备完整字段。
    """

    return {
        "id": fact_id,
        "kind": "verified",
        "summary": summary,
        "source": "tool",
        "evidence_refs": ["event-1"],
        "confidence": 1.0,
        "stage": "recon",
        "created_at": "2026-09-28T00:00:00Z",
        "supersedes": [],
    }


def make_intent(
    *,
    intent_id: str,
    status: str = "open",
) -> dict:
    return {
        "id": intent_id,
        "from_fact_ids": [],
        "description": "检查登录入口",
        "status": status,
        "topic": "authentication",
        "technique": "manual",
        "priority": 0.8,
        "owner": "",
        "result_fact_id": None,
        "attempt_count": 0,
        "created_by": "reason",
        "created_at": "2026-09-28T00:00:00Z",
        "updated_at": "2026-09-28T00:00:00Z",
    }


def test_scalar_fields_are_overwritten():
    state = make_state()
    projector = StateProjector()

    projected = projector.apply(
        state_before=state,
        update={
            "tier": 1,
            "success": True,
            "stage": "finished",
            "attack_plan": "检查文件上传",
        },
    )

    assert projected["tier"] == 1
    assert projected["success"] is True
    assert projected["stage"] == "finished"
    assert projected["attack_plan"] == "检查文件上传"

    # StateProjector 不应修改输入 State。
    assert state["tier"] == 0
    assert state["success"] is False
    assert state["stage"] == "bootstrap"
    assert state["attack_plan"] == ""


def test_messages_are_excluded_from_projection():
    state = make_state()

    state["messages"] = [
        HumanMessage(content="old message")
    ]

    projector = StateProjector()

    projected = projector.apply(
        state_before=state,
        update={
            "messages": [
                HumanMessage(content="new message")
            ],
            "tier": 1,
        },
    )

    # Checkpoint 结构化投影不应包含任何 messages。
    assert "messages" not in projected
    assert projected["tier"] == 1

    # 输入 State 中的原始消息不受影响。
    assert len(state["messages"]) == 1
    assert state["messages"][0].content == "old message"


def test_findings_are_appended_in_order():
    state = make_state()

    old_finding = {
        "stage": "recon",
        "summary": "发现登录入口",
    }

    new_finding = {
        "stage": "verify",
        "flag": "none",
    }

    state["findings"] = [old_finding]

    projector = StateProjector()

    projected = projector.apply(
        state_before=state,
        update={
            "findings": [new_finding],
        },
    )

    assert projected["findings"] == [
        old_finding,
        new_finding,
    ]

    # 创建了新列表，不和原 State 共用列表对象。
    assert (
        projected["findings"]
        is not state["findings"]
    )

    # 原列表没有被追加。
    assert state["findings"] == [old_finding]


def test_mutable_intent_accepts_partial_patch():
    state = make_state()

    state["intents"] = {
        "intent-1": make_intent(
            intent_id="intent-1"
        )
    }

    projector = StateProjector()

    projected = projector.apply(
        state_before=state,
        update={
            "intents": {
                "intent-1": {
                    "status": "running",
                    "attempt_count": 1,
                    "owner": "worker-1",
                }
            }
        },
    )

    intent = projected["intents"]["intent-1"]

    assert intent["status"] == "running"
    assert intent["attempt_count"] == 1
    assert intent["owner"] == "worker-1"

    # patch 中未出现的字段应得到保留。
    assert intent["description"] == "检查登录入口"
    assert intent["topic"] == "authentication"

    # 原 State 不应被 reducer 修改。
    original = state["intents"]["intent-1"]

    assert original["status"] == "open"
    assert original["attempt_count"] == 0
    assert original["owner"] == ""


def test_mutable_reducer_can_add_new_intent():
    state = make_state()
    projector = StateProjector()

    new_intent = make_intent(
        intent_id="intent-1"
    )

    projected = projector.apply(
        state_before=state,
        update={
            "intents": {
                "intent-1": new_intent,
            }
        },
    )

    assert (
        projected["intents"]["intent-1"]
        == new_intent
    )

    assert state["intents"] == {}


def test_same_immutable_fact_can_be_replayed():
    """
    内容完全相同的不可变 Fact 属于幂等重放，
    不应该抛出冲突异常。
    """

    state = make_state()

    fact = make_fact(
        fact_id="fact-1",
        summary="目标使用 PHP",
    )

    state["facts"] = {
        "fact-1": fact,
    }

    projector = StateProjector()

    projected = projector.apply(
        state_before=state,
        update={
            "facts": {
                "fact-1": {
                    **fact,
                }
            }
        },
    )

    assert projected["facts"]["fact-1"] == fact
    assert len(projected["facts"]) == 1


def test_immutable_fact_conflict_is_rejected():
    state = make_state()

    original_fact = make_fact(
        fact_id="fact-1",
        summary="目标使用 PHP",
    )

    state["facts"] = {
        "fact-1": original_fact,
    }

    projector = StateProjector()

    with pytest.raises(
        ValueError,
        match="immutable record conflict",
    ):
        projector.apply(
            state_before=state,
            update={
                "facts": {
                    "fact-1": {
                        **original_fact,
                        "summary": "目标使用 Java",
                    }
                }
            },
        )

    # 发生冲突后，原 State 仍然保持不变。
    assert (
        state["facts"]["fact-1"]["summary"]
        == "目标使用 PHP"
    )


def test_environment_fields_are_merged():
    state = make_state()

    state["environment"] = {
        "language": {
            "value": "php",
            "source": "tool",
            "evidence_refs": ["event-1"],
            "confidence": 0.9,
            "verified": True,
            "updated_at": "2026-09-28T00:00:00Z",
        }
    }

    projector = StateProjector()

    projected = projector.apply(
        state_before=state,
        update={
            "environment": {
                "dbms": {
                    "value": "mysql",
                    "source": "tool",
                    "evidence_refs": ["event-2"],
                    "confidence": 0.8,
                    "verified": False,
                    "updated_at": (
                        "2026-09-28T00:01:00Z"
                    ),
                }
            }
        },
    )

    assert (
        projected["environment"]["language"]["value"]
        == "php"
    )

    assert (
        projected["environment"]["dbms"]["value"]
        == "mysql"
    )

    # 原 State 中不应出现新加入的 dbms。
    assert "dbms" not in state["environment"]


def test_unknown_field_is_rejected():
    state = make_state()
    projector = StateProjector()

    with pytest.raises(
        KeyError,
        match="unknown checkpoint field",
    ):
        projector.apply(
            state_before=state,
            update={
                # 故意拼错 graph_revision。
                "graph_revison": 1,
            },
        )


def test_record_field_rejects_non_dict_update():
    state = make_state()
    projector = StateProjector()

    with pytest.raises(
        TypeError,
        match="update field 'facts' must be a dict",
    ):
        projector.apply(
            state_before=state,
            update={
                "facts": [
                    make_fact(
                        fact_id="fact-1",
                        summary="目标使用 PHP",
                    )
                ]
            },
        )


def test_findings_reject_non_list_update():
    state = make_state()
    projector = StateProjector()

    with pytest.raises(
        TypeError,
        match="update field 'findings' must be a list",
    ):
        projector.apply(
            state_before=state,
            update={
                "findings": {
                    "stage": "recon",
                    "summary": "错误的数据结构",
                }
            },
        )
