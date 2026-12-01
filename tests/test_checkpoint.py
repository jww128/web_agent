from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.domain.state import make_initial_state


def make_checkpoint_store(tmp_path):
    event_store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    return (
        event_store,
        CheckpointStore(event_store),
    )


def make_state():
    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )

    state["attack_plan"] = "测试登录入口"
    state["findings"] = [
        {
            "stage": "recon",
            "summary": "发现 /login",
        }
    ]

    return state


def test_checkpoint_round_trip(tmp_path):
    _, checkpoints = make_checkpoint_store(
        tmp_path
    )

    state = make_state()

    saved = checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="after-recon-0",
        state=state,
        next_node="recon_tool",
    )

    loaded = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert loaded is not None
    assert loaded.event_id == saved.event_id
    assert loaded.sequence == saved.sequence
    assert loaded.next_node == "recon_tool"

    assert (
        loaded.state["attack_plan"]
        == "测试登录入口"
    )

    # messages 由事件日志负责，不进入结构化快照。
    assert "messages" not in loaded.state


def test_round_snapshot_references_committed_current_facts(tmp_path):
    events, checkpoints = make_checkpoint_store(tmp_path)
    state = make_initial_state(target="fixture", goal="Review sample records", messages=[])
    state["tier"] = 1
    state["facts"] = {
        "old-fact": {"kind": "verified", "supersedes": []},
        "current-fact": {"kind": "verified", "supersedes": ["old-fact"]},
        "hypothesis": {"kind": "hypothesis", "supersedes": ["current-fact"]},
    }
    context_ref = ContextSnapshotStore(events.blob_store).save(messages=[])
    options = dict(
        thread_id="fixture", checkpoint_key="round-1", state=state, next_node="review",
        context_ref=context_ref, round_snapshot_pending=True,
    )

    checkpoint = checkpoints.save(**options)
    assert [event.event_type for event in events.iter_events("fixture")] == [EventType.CHECKPOINT]
    assert checkpoints.save(**options).event_id == checkpoint.event_id
    first = checkpoints.ensure_round_snapshot(thread_id="fixture", checkpoint_event_id=checkpoint.event_id)
    assert checkpoints.ensure_round_snapshot(thread_id="fixture", checkpoint_event_id=checkpoint.event_id) == first
    stored = list(events.iter_events("fixture"))
    assert [event.event_type for event in stored] == [EventType.CHECKPOINT, EventType.ROUND_SNAPSHOT]
    assert events.load_content(stored[-1]) == {
        "schema_version": 1,
        "round": 1,
        "checkpoint_event_id": checkpoint.event_id,
        "fact_ids": ["current-fact"],
    }
    assert checkpoints.load_latest(thread_id="fixture").context_ref == context_ref


def test_checkpoint_is_deep_copied(tmp_path):
    _, checkpoints = make_checkpoint_store(
        tmp_path
    )

    state = make_state()

    checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="after-recon-0",
        state=state,
        next_node="recon_tool",
    )

    # 保存之后修改原 State。
    state["findings"][0]["summary"] = "已被修改"

    loaded = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert loaded is not None

    # 持久化内容不应随原 State 改变。
    assert (
        loaded.state["findings"][0]["summary"]
        == "发现 /login"
    )


def test_latest_checkpoint_is_returned(tmp_path):
    _, checkpoints = make_checkpoint_store(
        tmp_path
    )

    first_state = make_state()

    checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="checkpoint-1",
        state=first_state,
        next_node="analyze",
    )

    second_state = {
        **first_state,
        "tier": 1,
        "attack_plan": "检查文件上传",
    }

    checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="checkpoint-2",
        state=second_state,
        next_node="exploit",
    )

    loaded = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert loaded is not None
    assert loaded.state["tier"] == 1
    assert loaded.state["attack_plan"] == "检查文件上传"
    assert loaded.next_node == "exploit"


def test_checkpoint_replay_is_idempotent(tmp_path):
    event_store, checkpoints = (
        make_checkpoint_store(tmp_path)
    )

    state = make_state()

    first = checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="after-recon-0",
        state=state,
        next_node="recon_tool",
    )

    replayed = checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="after-recon-0",
        state=state,
        next_node="recon_tool",
    )

    assert first.event_id == replayed.event_id

    events = list(
        event_store.iter_events("thread-1")
    )

    assert len(events) == 1
