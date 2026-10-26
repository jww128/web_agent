from dataclasses import FrozenInstanceError

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
)

from web_agent.context import _plan_message_partition


def prefix():
    return [
        SystemMessage(id="initial-system", content="unchanged instructions"),
        HumanMessage(id="initial-task", content="unchanged task information"),
    ]


def process_messages(count):
    return [
        AIMessage(id=f"process-{index}", content=f"process detail {index}")
        for index in range(count)
    ]


def tool_group(label="group", count=2):
    request = AIMessage(
        id=f"{label}-request",
        content="original process",
        tool_calls=[
            {
                "name": "local_task",
                "args": {"index": index},
                "id": f"{label}-call-{index}",
                "type": "tool_call",
            }
            for index in range(count)
        ],
    )
    results = [
        ToolMessage(
            id=f"{label}-result-{index}",
            tool_call_id=f"{label}-call-{index}",
            content=f"original result {index}",
        )
        for index in range(count)
    ]
    return [request, *results]


def ids(messages):
    return tuple(message.id for message in messages)


def test_default_keeps_fixed_prefix_and_twelve_recent_messages():
    messages = prefix() + process_messages(20)

    plan = _plan_message_partition(messages)

    assert plan.prefix_ids == ("initial-system", "initial-task")
    assert plan.archive_ids == tuple(f"process-{index}" for index in range(8))
    assert plan.recent_ids == tuple(f"process-{index}" for index in range(8, 20))
    assert plan.retained_ids == plan.prefix_ids + plan.recent_ids


@pytest.mark.parametrize("body_count", [0, 1, 11, 12])
def test_short_window_is_retained_in_full(body_count):
    messages = prefix() + process_messages(body_count)

    plan = _plan_message_partition(messages)

    assert plan.archive_ids == ()
    assert plan.recent_ids == ids(messages[2:])
    assert plan.retained_ids == ids(messages)


def test_later_system_or_user_messages_are_not_pinned_implicitly():
    messages = prefix() + [
        SystemMessage(id="later-system", content="temporary note"),
        HumanMessage(id="later-user", content="follow-up input"),
        AIMessage(id="recent", content="current process"),
    ]

    plan = _plan_message_partition(messages, keep_recent=1)

    assert plan.prefix_ids == ids(messages[:2])
    assert plan.archive_ids == ("later-system", "later-user")
    assert plan.recent_ids == ("recent",)


@pytest.mark.parametrize(
    "keep_recent, archive_count",
    [(1, 5), (2, 4), (3, 1), (4, 1), (5, 1), (6, 0)],
)
def test_boundary_never_splits_complete_tool_group(keep_recent, archive_count):
    group = tool_group()
    messages = prefix() + [
        AIMessage(id="old", content="earlier process"),
        *group,
        AIMessage(id="tail-1", content="recent process 1"),
        AIMessage(id="tail-2", content="recent process 2"),
    ]

    plan = _plan_message_partition(messages, keep_recent=keep_recent)

    assert plan.archive_ids == ids(messages[2:2 + archive_count])
    assert plan.recent_ids == ids(messages[2 + archive_count:])
    group_ids = set(ids(group))
    assert group_ids.issubset(plan.archive_ids) or group_ids.issubset(plan.recent_ids)


def test_out_of_order_results_are_kept_with_their_request():
    group = tool_group()
    messages = prefix() + [group[0], *reversed(group[1:])]

    plan = _plan_message_partition(messages, keep_recent=1)

    assert plan.archive_ids == ()
    assert plan.recent_ids == ids(messages[2:])


@pytest.mark.parametrize("returned_count", [0, 1, 2])
def test_pending_tail_group_is_retained_in_full(returned_count):
    group = tool_group(count=3)[:1 + returned_count]
    older = process_messages(5)
    messages = prefix() + older + group

    plan = _plan_message_partition(messages, keep_recent=1)

    assert plan.archive_ids == ids(older)
    assert plan.recent_ids == ids(group)


def test_complete_group_can_expand_recent_window_beyond_twelve():
    older = process_messages(20)
    group = tool_group(count=15)
    tail = AIMessage(id="tail", content="latest process")

    plan = _plan_message_partition(prefix() + older + group + [tail])

    assert plan.archive_ids == ids(older)
    assert plan.recent_ids == ids(group + [tail])
    assert len(plan.recent_ids) == 17


def test_process_metadata_and_long_tool_output_are_not_rewritten():
    group = tool_group(count=1)
    group[1].content = "long tool output\n" * 4000
    group[1].artifact = {"rows": list(range(200))}
    process = AIMessage(
        id="detailed-process",
        content=[{"type": "text", "text": "full process\n" * 2000}],
        additional_kwargs={"process_notes": {"steps": ["one", "two"]}},
    )
    messages = prefix() + process_messages(20) + group + [process]
    before = [message_to_dict(message) for message in messages]

    plan = _plan_message_partition(messages)

    assert "detailed-process" in plan.recent_ids
    assert ids(group)[0] in plan.recent_ids
    assert ids(group)[1] in plan.recent_ids
    assert [message_to_dict(message) for message in messages] == before
    assert process.additional_kwargs["process_notes"]["steps"] == ["one", "two"]


def test_same_input_produces_same_immutable_plan_without_summary(monkeypatch):
    from web_agent import context

    def forbidden_summary(*args, **kwargs):
        raise AssertionError("partition planning must not generate a summary")

    monkeypatch.setattr(context, "summarize_history", forbidden_summary)
    messages = prefix() + process_messages(15)

    first = _plan_message_partition(messages)
    second = _plan_message_partition(tuple(messages))

    assert first == second
    with pytest.raises(FrozenInstanceError):
        first.archive_ids = ()
    assert second.archive_ids == ("process-0", "process-1", "process-2")


@pytest.mark.parametrize("include_pending", [False, True])
def test_partition_invariants_at_every_possible_cut(include_pending):
    first_group = tool_group("first")
    second_group = tool_group("second", count=3)
    body = [
        AIMessage(id="before", content="earlier process"),
        *first_group,
        HumanMessage(id="middle", content="follow-up"),
        *second_group,
        AIMessage(id="after", content="recent process"),
    ]
    pending_group = tool_group("pending", count=2)[:2] if include_pending else []
    messages = prefix() + body + pending_group

    # 对每一个可能的切分位置验证覆盖、互斥、顺序及关联完整性。
    for keep_recent in range(1, len(messages) + 3):
        plan = _plan_message_partition(messages, keep_recent=keep_recent)
        assert plan.prefix_ids + plan.archive_ids + plan.recent_ids == ids(messages)
        assert set(plan.prefix_ids).isdisjoint(plan.archive_ids)
        assert set(plan.prefix_ids).isdisjoint(plan.recent_ids)
        assert set(plan.archive_ids).isdisjoint(plan.recent_ids)
        assert len(plan.recent_ids) >= min(keep_recent, len(messages) - 2)
        for group in (first_group, second_group):
            group_ids = set(ids(group))
            assert (
                group_ids.issubset(plan.archive_ids)
                or group_ids.issubset(plan.recent_ids)
            )
        assert set(ids(pending_group)).issubset(plan.recent_ids)


@pytest.mark.parametrize("keep_recent", [0, -1])
def test_non_positive_recent_count_is_rejected(keep_recent):
    with pytest.raises(ValueError, match="positive"):
        _plan_message_partition(prefix(), keep_recent=keep_recent)


@pytest.mark.parametrize("keep_recent", [True, 1.5, "12", None])
def test_non_integer_recent_count_is_rejected(keep_recent):
    with pytest.raises(TypeError, match="must be an int"):
        _plan_message_partition(prefix(), keep_recent=keep_recent)


def test_iterator_is_rejected_without_being_consumed():
    messages = prefix()
    iterator = iter(messages)
    with pytest.raises(TypeError, match="must be a sequence"):
        _plan_message_partition(iterator)
    assert list(iterator) == messages


@pytest.mark.parametrize(
    "make_messages",
    [
        lambda: [],
        lambda: prefix()[:1],
        lambda: [HumanMessage(id="first", content="task"), prefix()[1]],
        lambda: [prefix()[0], AIMessage(id="second", content="process")],
        lambda: [prefix()[0], SystemMessage(id="second", content="note"), prefix()[1]],
    ],
)
def test_missing_or_shifted_initial_prefix_is_rejected(make_messages):
    with pytest.raises(ValueError, match="must form the prefix"):
        _plan_message_partition(make_messages())


@pytest.mark.parametrize("message_id", [None, ""])
def test_missing_id_is_not_generated_or_changed(message_id):
    message = AIMessage(id=message_id, content="original process")
    messages = prefix() + [message]
    before = [message_to_dict(item) for item in messages]
    with pytest.raises(ValueError, match="non-empty id"):
        _plan_message_partition(messages)
    assert [message_to_dict(item) for item in messages] == before


def test_duplicate_message_ids_are_rejected():
    messages = prefix() + [AIMessage(id="initial-task", content="another message")]
    with pytest.raises(ValueError, match="duplicate message id"):
        _plan_message_partition(messages)


@pytest.mark.parametrize(
    "message, error",
    [
        ("not a message", "non-message"),
        (RemoveMessage(id="old"), "updates or chunks"),
        (AIMessageChunk(id="chunk", content="partial"), "updates or chunks"),
        (BaseMessage(id="custom", type="custom", content="custom"), "unsupported"),
    ],
)
def test_unresolved_or_unsupported_input_is_rejected(message, error):
    with pytest.raises(TypeError, match=error):
        _plan_message_partition(prefix() + [message])


@pytest.mark.parametrize("next_message", ["user", "system", "new-call"])
def test_incomplete_group_cannot_be_followed_by_another_round(next_message):
    messages = prefix() + tool_group()[:2]
    follow_up = {
        "user": HumanMessage(id="follow-up", content="another input"),
        "system": SystemMessage(id="follow-up", content="another note"),
        "new-call": tool_group("another")[0],
    }[next_message]
    messages.append(follow_up)
    before = [message_to_dict(item) for item in messages]

    with pytest.raises(ValueError, match="unfinished tool call"):
        _plan_message_partition(messages)
    assert [message_to_dict(item) for item in messages] == before


def test_orphan_result_is_rejected():
    with pytest.raises(ValueError, match="no matching call"):
        _plan_message_partition(prefix() + tool_group()[1:])


@pytest.mark.parametrize("result_id", ["group-call-0", "unknown-call"])
def test_duplicate_or_unknown_result_is_rejected(result_id):
    messages = prefix() + tool_group()[:2] + [
        ToolMessage(id="extra-result", tool_call_id=result_id, content="extra")
    ]
    with pytest.raises(ValueError, match="unexpected or duplicate"):
        _plan_message_partition(messages)


def test_result_after_completed_group_is_rejected():
    messages = prefix() + tool_group() + [
        ToolMessage(id="extra-result", tool_call_id="group-call-0", content="extra")
    ]
    with pytest.raises(ValueError, match="no matching call"):
        _plan_message_partition(messages)


@pytest.mark.parametrize("call_id", [None, ""])
def test_missing_call_identity_is_rejected(call_id):
    request = tool_group()[0]
    request.tool_calls[0]["id"] = call_id
    with pytest.raises(ValueError, match="tool call must have a non-empty id"):
        _plan_message_partition(prefix() + [request])


def test_duplicate_call_identity_is_rejected():
    request = tool_group()[0]
    request.tool_calls[1]["id"] = request.tool_calls[0]["id"]
    with pytest.raises(ValueError, match="duplicate tool call id"):
        _plan_message_partition(prefix() + [request])
