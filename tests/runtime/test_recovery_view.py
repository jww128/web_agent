import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langgraph.graph.message import add_messages

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import make_initial_state


def make_components(tmp_path):
    store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    recorder = EventRecorder(store)
    checkpoints = CheckpointStore(store)
    snapshots = ContextSnapshotStore(store.blob_store)

    loader = RecoveryLoader(
        checkpoint_store=checkpoints,
        message_rebuilder=MessageRebuilder(store),
        context_snapshots=snapshots,
    )

    return store, recorder, checkpoints, snapshots, loader


def save_checkpoint(checkpoints, snapshots, messages):
    """创建本文件各测试使用的标准恢复点。"""
    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=messages,
    )
    state["summary"] = "保存时的摘要"
    state["findings"] = [{"summary": "原始发现"}]

    return checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="checkpoint-1",
        state=state,
        next_node="exploit",
        context_ref=snapshots.save(messages=messages),
    )


def test_load_latest_restores_window_and_bounds_history(tmp_path):
    """恢复压缩后的窗口，同时保留有边界的原始历史。"""
    _, recorder, checkpoints, snapshots, _ = make_components(
        tmp_path
    )

    original = [
        SystemMessage(id="system-1", content="系统提示"),
        HumanMessage(id="old-user", content="旧问题"),
        AIMessage(id="old-ai", content="旧回答"),
        HumanMessage(id="recent-user", content="继续分析"),
    ]

    for message in original:
        recorder.record_message(
            thread_id="thread-1",
            message=message,
        )

    active = add_messages(
        original,
        [
            RemoveMessage(id="old-user"),
            RemoveMessage(id="old-ai"),
        ],
    )

    saved = save_checkpoint(
        checkpoints,
        snapshots,
        active,
    )

    # 模拟下一轮已经产生消息，但尚未提交新 Checkpoint。
    recorder.record_message(
        thread_id="thread-1",
        message=AIMessage(
            id="uncommitted",
            content="尚未提交",
        ),
    )

    # 重新创建对象，确认恢复依赖磁盘数据。
    _, _, _, _, reopened = make_components(tmp_path)

    view = reopened.load_latest(
        thread_id="thread-1",
        include_history=True,
    )

    assert view is not None
    assert view.active_messages is not None
    assert view.message_history is not None

    assert view.checkpoint_event_id == saved.event_id
    assert view.checkpoint_sequence == saved.sequence
    assert view.next_node == "exploit"

    assert [m.id for m in view.active_messages] == [
        "system-1",
        "recent-user",
    ]

    assert [m.id for m in view.message_history] == [
        "system-1",
        "old-user",
        "old-ai",
        "recent-user",
    ]

    restored = view.to_state()

    assert [m.id for m in restored["messages"]] == [
        "system-1",
        "recent-user",
    ]
    assert restored["summary"] == "保存时的摘要"
    assert "messages" not in view.structured_state


def test_history_is_not_loaded_by_default(tmp_path, monkeypatch):
    """普通恢复不应扫描整个历史日志。"""
    _, _, checkpoints, snapshots, loader = make_components(
        tmp_path
    )

    save_checkpoint(
        checkpoints,
        snapshots,
        [
            SystemMessage(
                id="system-1",
                content="系统提示",
            )
        ],
    )

    def unexpected_history(**kwargs):
        raise AssertionError(
            "history should be loaded only on request"
        )

    # 如果加载器错误地读取历史，这个测试会立即失败。
    monkeypatch.setattr(
        loader.message_rebuilder,
        "load_messages",
        unexpected_history,
    )

    view = loader.load_latest(thread_id="thread-1")

    assert view is not None
    assert view.active_messages is not None
    assert view.message_history is None


def test_empty_context_is_restorable(tmp_path):
    """已保存的空窗口与缺失窗口应严格区分。"""
    _, _, checkpoints, snapshots, loader = make_components(
        tmp_path
    )

    save_checkpoint(checkpoints, snapshots, [])

    view = loader.load_latest(
        thread_id="thread-1",
        include_history=True,
    )

    assert view is not None
    assert view.active_messages == ()
    assert view.message_history == ()
    assert view.to_state()["messages"] == []


# Python 语法：参数化测试。
# 分别验证旧 v1 和没有记录窗口的 v2。
@pytest.mark.parametrize("schema_version", [1, 2])
def test_legacy_without_context_cannot_build_state(
    tmp_path,
    schema_version,
):
    store, recorder, _, _, loader = make_components(tmp_path)

    recorder.record_message(
        thread_id="thread-1",
        message=SystemMessage(
            id="system-1",
            content="系统提示",
        ),
    )

    payload = {
        "schema_version": schema_version,
        "next_node": "recon",
        "state": {"summary": "旧摘要"},
    }

    if schema_version == 2:
        payload["context_ref"] = None

    store.append(
        thread_id="thread-1",
        event_type=EventType.CHECKPOINT,
        content=payload,
    )

    view = loader.load_latest(
        thread_id="thread-1",
        include_history=True,
    )

    assert view is not None
    assert view.active_messages is None
    assert view.message_history is not None
    assert [m.id for m in view.message_history] == [
        "system-1"
    ]

    # 可以查看历史，但不能据此猜测运行窗口。
    with pytest.raises(ValueError, match="no context_ref"):
        view.to_state()


def test_broken_context_does_not_fall_back_to_history(tmp_path):
    """即使历史存在，损坏的窗口引用也必须报错。"""
    store, recorder, _, _, loader = make_components(tmp_path)

    recorder.record_message(
        thread_id="thread-1",
        message=SystemMessage(
            id="system-1",
            content="历史仍可读取",
        ),
    )

    # 直接写入异常数据，模拟引用内容缺失。
    # 正常 CheckpointStore.save 会提前阻止这种引用。
    store.append(
        thread_id="thread-1",
        event_type=EventType.CHECKPOINT,
        content={
            "schema_version": 2,
            "next_node": "exploit",
            "state": {},
            "context_ref": "sha256:" + "0" * 64,
        },
    )

    with pytest.raises(FileNotFoundError):
        loader.load_latest(
            thread_id="thread-1",
            include_history=True,
        )


def test_to_state_returns_independent_copies(tmp_path):
    """修改一次恢复结果，不应污染视图或下次恢复。"""
    _, _, checkpoints, snapshots, loader = make_components(
        tmp_path
    )

    save_checkpoint(
        checkpoints,
        snapshots,
        [
            SystemMessage(
                id="system-1",
                content="原始提示",
            )
        ],
    )

    view = loader.load_latest(thread_id="thread-1")
    assert view is not None
    assert view.active_messages is not None

    first = view.to_state()
    first["findings"][0]["summary"] = "已修改"
    first["messages"][0].content = "已修改"

    second = view.to_state()

    assert (
        view.structured_state["findings"][0]["summary"]
        == "原始发现"
    )
    assert view.active_messages[0].content == "原始提示"

    assert second["findings"][0]["summary"] == "原始发现"
    assert second["messages"][0].content == "原始提示"


def test_no_checkpoint_returns_none(tmp_path):
    _, _, _, _, loader = make_components(tmp_path)

    assert loader.load_latest(thread_id="missing") is None
