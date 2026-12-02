import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.domain.state import make_initial_state


def make_components(tmp_path):
    events = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    return (
        events,
        CheckpointStore(events),
        ContextSnapshotStore(events.blob_store),
    )


def test_checkpoint_binds_its_own_context(tmp_path):
    _, checkpoints, snapshots = make_components(tmp_path)

    messages = [
        SystemMessage(id="system-1", content="系统提示"),
        HumanMessage(id="user-1", content="分析目标"),
    ]
    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=messages,
    )
    state["summary"] = "保存时的摘要"

    context_ref = snapshots.save(messages=messages)
    saved = checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="checkpoint-1",
        state=state,
        next_node="recon",
        context_ref=context_ref,
    )

    # 后面产生新的窗口，不应改变旧 Checkpoint 的引用。
    snapshots.save(
        messages=[
            SystemMessage(id="system-1", content="后来的内容")
        ]
    )

    # 重新创建对象，确认关联确实保存在磁盘上。
    _, reopened_checkpoints, reopened_snapshots = (
        make_components(tmp_path)
    )
    loaded = reopened_checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert loaded is not None
    assert loaded.schema_version == 2
    assert loaded.event_id == saved.event_id
    assert loaded.context_ref == context_ref
    assert loaded.state["summary"] == "保存时的摘要"
    assert "messages" not in loaded.state

    restored = reopened_snapshots.load(
        content_ref=loaded.context_ref
    )
    assert [m.id for m in restored] == [
        "system-1",
        "user-1",
    ]
    assert restored[0].content == "系统提示"


def test_v1_checkpoint_remains_readable(tmp_path):
    events, checkpoints, _ = make_components(tmp_path)

    # 模拟升级之前已经存在的持久化数据。
    events.append(
        thread_id="legacy-thread",
        event_type=EventType.CHECKPOINT,
        content={
            "schema_version": 1,
            "next_node": "recon",
            "state": {"target": "legacy-target"},
        },
    )

    loaded = checkpoints.load_latest(
        thread_id="legacy-thread"
    )

    assert loaded is not None
    assert loaded.schema_version == 1
    assert loaded.context_ref is None
    assert loaded.state["target"] == "legacy-target"


def test_missing_context_blob_prevents_checkpoint(tmp_path):
    _, checkpoints, _ = make_components(tmp_path)

    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )

    with pytest.raises(FileNotFoundError):
        checkpoints.save(
            thread_id="thread-1",
            checkpoint_key="broken-checkpoint",
            state=state,
            next_node="recon",
            context_ref="sha256:" + "0" * 64,
        )

    # 保存失败，不能留下一个已发布的 Checkpoint。
    assert checkpoints.load_latest(
        thread_id="thread-1"
    ) is None


def test_v2_requires_explicit_context_ref_field(tmp_path):
    events, checkpoints, _ = make_components(tmp_path)

    events.append(
        thread_id="thread-1",
        event_type=EventType.CHECKPOINT,
        content={
            "schema_version": 2,
            "next_node": None,
            "state": {},
            # 故意遗漏 context_ref。
        },
    )

    with pytest.raises(ValueError, match="missing context_ref"):
        checkpoints.load_latest(thread_id="thread-1")
