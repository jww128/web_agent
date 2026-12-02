import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    message_to_dict,
)
from langgraph.graph import START, END, StateGraph

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node
from web_agent.domain.state import State, make_initial_state
from web_agent.runtime.state_projector import StateProjector


def make_persistence(tmp_path):
    """
    创建测试使用的完整持久化链路。

    tmp_path 是 pytest 提供的 fixture：
    每个测试获得独立的临时目录，避免数据互相影响。
    """
    event_store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    checkpoint_store = CheckpointStore(event_store)

    persistence = NodePersistence(
        event_bridge=NodeOutputRecorder(
            EventRecorder(event_store)
        ),
        state_projector=StateProjector(),
        checkpoint_store=checkpoint_store,
        context_snapshots=ContextSnapshotStore(
            event_store.blob_store
        ),
    )

    return event_store, checkpoint_store, persistence


def make_state():
    return make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )


def make_config():
    return {
        "configurable": {
            "thread_id": "thread-1",
        }
    }


def test_wrapped_node_records_event_and_checkpoint(tmp_path):
    """节点输出应同时生成事件、消息快照和 Checkpoint。"""
    events, checkpoints, persistence = make_persistence(tmp_path)

    def example_node(state):
        return {
            "messages": [
                SystemMessage(content="节点输出")
            ],
            "tier": 1,
        }

    wrapped = wrap_function_node(
        node_name="example",
        node=example_node,
        persistence=persistence,
        next_node_resolver=fixed_next_node("exploit"),
    )

    update = wrapped(
        make_state(),
        make_config(),
    )

    assert update["tier"] == 1
    assert update["messages"][0].id is not None

    # Python 语法：列表推导式。
    # 按顺序提取事件类型，同时检查数量和顺序。
    assert [
        event.event_type
        for event in events.iter_events("thread-1")
    ] == [
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
        EventType.CHECKPOINT,
    ]

    checkpoint = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert checkpoint is not None
    assert checkpoint.state["tier"] == 1
    assert checkpoint.next_node == "exploit"
    assert checkpoint.context_ref is not None
    assert "messages" not in checkpoint.state

    restored = persistence.context_snapshots.load(
        content_ref=checkpoint.context_ref
    )

    # 初始窗口为空，因此保存的窗口应等于本次新增消息。
    assert [
        message_to_dict(message)
        for message in restored
    ] == [
        message_to_dict(message)
        for message in update["messages"]
    ]


def test_dynamic_resolver_sees_new_messages(tmp_path):
    """动态路由应读取节点执行后的消息窗口。"""

    # Python 语法：元组解包。
    # _ 表示这里不使用返回的 EventStore。
    _, checkpoints, persistence = make_persistence(tmp_path)

    def example_node(state):
        return {
            "messages": [
                SystemMessage(content="route-to-tool")
            ]
        }

    def dynamic_router(state):
        if state["messages"][-1].content == "route-to-tool":
            return "tool"

        return "finish"

    wrapped = wrap_function_node(
        node_name="example",
        node=example_node,
        persistence=persistence,
        next_node_resolver=dynamic_router,
    )

    wrapped(
        make_state(),
        make_config(),
    )

    checkpoint = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert checkpoint is not None
    assert checkpoint.next_node == "tool"
    assert checkpoint.context_ref is not None
    assert "messages" not in checkpoint.state

    restored = persistence.context_snapshots.load(
        content_ref=checkpoint.context_ref
    )

    assert restored[-1].content == "route-to-tool"


def test_replaying_node_does_not_duplicate_events(tmp_path):
    """相同逻辑执行重放时，应保留相同消息 ID 和恢复点。"""
    events, checkpoints, persistence = make_persistence(tmp_path)

    def example_node(state):
        # 同时覆盖返回单条消息的形式。
        return {
            "messages": SystemMessage(
                content="same output"
            ),
            "tier": 1,
        }

    wrapped = wrap_function_node(
        node_name="example",
        node=example_node,
        persistence=persistence,
        next_node_resolver=fixed_next_node("exploit"),
    )

    state = make_state()
    config = make_config()

    first_update = wrapped(state, config)
    first_checkpoint = checkpoints.load_latest(
        thread_id="thread-1"
    )

    # 使用相同执行前状态，模拟同一次逻辑执行的重放。
    second_update = wrapped(state, config)
    second_checkpoint = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert first_update["messages"][0].id is not None
    assert (
        first_update["messages"][0].id
        == second_update["messages"][0].id
    )

    assert first_checkpoint is not None
    assert second_checkpoint is not None
    assert first_checkpoint.context_ref is not None

    assert (
        first_checkpoint.event_id
        == second_checkpoint.event_id
    )
    assert (
        first_checkpoint.context_ref
        == second_checkpoint.context_ref
    )

    # 重放后仍只有这三条事件。
    assert [
        event.event_type
        for event in events.iter_events("thread-1")
    ] == [
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
        EventType.CHECKPOINT,
    ]


def test_saved_context_matches_graph_state(tmp_path):
    """保存的窗口应与真实 LangGraph 合并后的状态一致。"""
    _, checkpoints, persistence = make_persistence(tmp_path)

    before = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[
            SystemMessage(
                id="system-1",
                content="系统提示",
            ),
            HumanMessage(
                id="old-user",
                content="旧问题",
            ),
            AIMessage(
                id="old-ai",
                content="旧回答",
            ),
            HumanMessage(
                id="recent-user",
                content="继续分析",
            ),
        ],
    )

    # 故意不设置 ID，检查规范化是否正确。
    original = SystemMessage(content="新的计划")

    def example_node(state):
        return {
            "messages": [
                RemoveMessage(id="old-user"),
                RemoveMessage(id="old-ai"),
                original,
            ],
            "summary": "保存时的摘要",
            "epoch": 1,
        }

    wrapped = wrap_function_node(
        node_name="example",
        node=example_node,
        persistence=persistence,
        next_node_resolver=fixed_next_node(None),
    )

    # 真正执行一个小图，覆盖 config 注入与消息 reducer。
    # 测试不调用模型，也不执行外部工具。
    builder = StateGraph(State)
    builder.add_node("example", wrapped)
    builder.add_edge(START, "example")
    builder.add_edge("example", END)

    result = builder.compile().invoke(
        before,
        make_config(),
    )

    checkpoint = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert checkpoint is not None
    assert checkpoint.context_ref is not None
    assert checkpoint.next_node is None

    restored = persistence.context_snapshots.load(
        content_ref=checkpoint.context_ref
    )

    # 比较完整消息，包括内容、ID 和其他元数据。
    assert [
        message_to_dict(message)
        for message in restored
    ] == [
        message_to_dict(message)
        for message in result["messages"]
    ]

    assert [
        message.id
        for message in restored[:2]
    ] == [
        "system-1",
        "recent-user",
    ]
    assert len(restored) == 3

    assert checkpoint.state["summary"] == "保存时的摘要"
    assert checkpoint.state["epoch"] == 1

    # 规范化应复制消息，不修改节点提供的原对象。
    assert original.id is None


def test_failed_snapshot_keeps_previous_checkpoint(
    tmp_path,
    monkeypatch,
):
    """新窗口保存失败时，最新恢复点应保持不变。"""
    _, checkpoints, persistence = make_persistence(tmp_path)
    before = make_state()

    persistence.commit(
        thread_id="thread-1",
        node_name="example",
        state_before=before,
        update={"tier": 1},
        next_node_resolver=fixed_next_node("exploit"),
    )

    previous = checkpoints.load_latest(
        thread_id="thread-1"
    )
    assert previous is not None

    def fail_save(**kwargs):
        # Python 语法：**kwargs 收集按关键字传入的参数。
        raise OSError("snapshot write failed")

    # pytest 的 monkeypatch 临时替换对象方法，
    # 测试结束后自动恢复原方法。
    monkeypatch.setattr(
        persistence.context_snapshots,
        "save",
        fail_save,
    )

    with pytest.raises(
        OSError,
        match="snapshot write failed",
    ):
        persistence.commit(
            thread_id="thread-1",
            node_name="example",

            # Python 语法：字典解包。
            # 创建新字典，并用后面的 tier 覆盖旧值。
            state_before={**before, "tier": 1},

            update={"tier": 2},
            next_node_resolver=fixed_next_node("exploit"),
        )

    current = checkpoints.load_latest(
        thread_id="thread-1"
    )

    assert current is not None
    assert current.event_id == previous.event_id
    assert current.context_ref == previous.context_ref
    assert current.state["tier"] == 1
