import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from web_agent.checkpoint import CheckpointStore
from web_agent.event_recorder import EventRecorder
from web_agent.event_store import BlobStore, EventStore
from web_agent.message_rebuilder import MessageRebuilder
from web_agent.recovery_view import RecoveryLoader
from web_agent.state import make_initial_state


def make_components(tmp_path):
    store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    checkpoints = CheckpointStore(store)
    loader = RecoveryLoader(
        checkpoint_store=checkpoints,
        message_rebuilder=MessageRebuilder(store),
    )
    return EventRecorder(store), checkpoints, loader


def test_load_latest_stops_at_checkpoint(tmp_path):
    recorder, checkpoints, loader = make_components(tmp_path)
    thread_id = "thread-1"

    initial_messages = [
        SystemMessage(id="system-1", content="只处理授权目标"),
        HumanMessage(id="user-1", content="分析目标"),
    ]
    for message in initial_messages:
        recorder.record_message(
            thread_id=thread_id,
            message=message,
        )

    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=initial_messages,
    )
    state["attack_plan"] = "检查登录入口"

    saved = checkpoints.save(
        thread_id=thread_id,
        checkpoint_key="after-recon-1",
        state=state,
        next_node="exploit",
    )

    # 模拟 Checkpoint 之后产生了消息，但尚未完成下一次提交。
    recorder.record_message(
        thread_id=thread_id,
        message=AIMessage(
            id="ai-uncommitted",
            content="尚未提交的分析",
        ),
    )

    view = loader.load_latest(thread_id=thread_id)

    assert view is not None
    assert view.checkpoint_sequence == saved.sequence
    assert view.next_node == "exploit"
    assert view.structured_state["attack_plan"] == "检查登录入口"
    assert [m.id for m in view.message_history] == [
        "system-1",
        "user-1",
    ]
    assert "messages" not in view.structured_state


def test_no_checkpoint_returns_none(tmp_path):
    _, _, loader = make_components(tmp_path)

    assert loader.load_latest(thread_id="missing") is None


def test_checkpoint_without_message_snapshots_fails(tmp_path):
    _, checkpoints, loader = make_components(tmp_path)

    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )
    checkpoints.save(
        thread_id="legacy-thread",
        checkpoint_key="legacy-1",
        state=state,
        next_node="recon",
    )

    with pytest.raises(ValueError, match="no message snapshots"):
        loader.load_latest(thread_id="legacy-thread")