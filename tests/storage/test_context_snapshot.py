import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
)
from langgraph.graph.message import add_messages

from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore


def test_removed_messages_remain_in_old_snapshot(tmp_path):
    root = tmp_path / "blobs"
    store = ContextSnapshotStore(BlobStore(root))

    original = [
        SystemMessage(id="system-1", content="系统提示"),
        HumanMessage(id="user-1", content="检查目标"),
        AIMessage(
            id="ai-1",
            content="",
            tool_calls=[{
                "id": "call-1",
                "name": "http_request",
                "args": {},
                "type": "tool_call",
            }],
        ),
        ToolMessage(
            id="tool-1",
            content="HTTP 200",
            tool_call_id="call-1",
            artifact={"status_code": 200},
        ),
    ]
    old_ref = store.save(messages=original)

    # 模拟从运行窗口中删除一个完整的工具调用轮次。
    current = add_messages(
        original,
        [
            RemoveMessage(id="ai-1"),
            RemoveMessage(id="tool-1"),
        ],
    )
    current_ref = store.save(messages=current)

    # 重新创建存储对象，确认恢复依赖磁盘内容。
    reopened = ContextSnapshotStore(BlobStore(root))

    restored_current = reopened.load(
        content_ref=current_ref
    )
    assert [m.id for m in restored_current] == [
        "system-1",
        "user-1",
    ]

    restored_old = reopened.load(content_ref=old_ref)

    # 比较完整消息数据，包括工具关联和 artifact。
    assert [
        message_to_dict(m) for m in restored_old
    ] == [
        message_to_dict(m) for m in original
    ]


def test_same_message_id_keeps_both_versions(tmp_path):
    store = ContextSnapshotStore(
        BlobStore(tmp_path / "blobs")
    )

    original = [AIMessage(id="ai-1", content="旧内容")]
    old_ref = store.save(messages=original)

    current = add_messages(
        original,
        [AIMessage(id="ai-1", content="新内容")],
    )
    current_ref = store.save(messages=current)

    assert old_ref != current_ref
    assert store.load(content_ref=old_ref)[0].content == "旧内容"
    assert store.load(content_ref=current_ref)[0].content == "新内容"

    # 同一个窗口重复保存，应得到同一个引用。
    assert store.save(messages=current) == current_ref


# Python 语法：参数化测试。
# pytest 会分别使用下面三组输入执行同一个测试函数。
@pytest.mark.parametrize(
    "messages",
    [
        [HumanMessage(content="没有 ID")],
        [
            HumanMessage(id="same-id", content="第一条"),
            HumanMessage(id="same-id", content="第二条"),
        ],
        [RemoveMessage(id="user-1")],
    ],
)
def test_invalid_context_is_rejected(tmp_path, messages):
    store = ContextSnapshotStore(
        BlobStore(tmp_path / "blobs")
    )

    with pytest.raises(ValueError):
        store.save(messages=messages)
