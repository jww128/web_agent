from langchain_core.messages import SystemMessage

from web_agent.checkpoint import CheckpointStore
from web_agent.event_recorder import EventRecorder
from web_agent.event_store import (
    BlobStore,
    EventStore,
    EventType,
)
from web_agent.graph_event_bridge import (
    NodeOutputRecorder,
)
from web_agent.node_persistence import (
    NodePersistence,
    fixed_next_node,
)
from web_agent.node_wrappers import wrap_function_node
from web_agent.state import make_initial_state
from web_agent.state_projector import StateProjector


def make_persistence(tmp_path):
    event_store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    event_bridge = NodeOutputRecorder(
        EventRecorder(event_store)
    )

    checkpoint_store = CheckpointStore(
        event_store
    )

    persistence = NodePersistence(
        event_bridge=event_bridge,
        state_projector=StateProjector(),
        checkpoint_store=checkpoint_store,
    )

    return (
        event_store,
        checkpoint_store,
        persistence,
    )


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


def test_wrapped_node_records_event_and_checkpoint(
    tmp_path,
):
    (
        event_store,
        checkpoint_store,
        persistence,
    ) = make_persistence(tmp_path)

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
        next_node_resolver=(
            fixed_next_node("exploit")
        ),
    )

    update = wrapped(
        make_state(),
        make_config(),
    )

    assert update["tier"] == 1

    events = list(
        event_store.iter_events("thread-1")
    )

    assert len(events) == 2
    assert events[0].event_type == (
        EventType.SYSTEM_MESSAGE
    )
    assert events[1].event_type == (
        EventType.CHECKPOINT
    )

    checkpoint = checkpoint_store.load_latest(
        thread_id="thread-1"
    )

    assert checkpoint is not None
    assert checkpoint.state["tier"] == 1
    assert checkpoint.next_node == "exploit"
    assert "messages" not in checkpoint.state


def test_dynamic_resolver_sees_new_messages(
    tmp_path,
):
    (
        _,
        checkpoint_store,
        persistence,
    ) = make_persistence(tmp_path)

    def example_node(state):
        return {
            "messages": [
                SystemMessage(
                    content="route-to-tool"
                )
            ]
        }

    def dynamic_router(state):
        last_message = state["messages"][-1]

        if last_message.content == "route-to-tool":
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

    checkpoint = checkpoint_store.load_latest(
        thread_id="thread-1"
    )

    assert checkpoint is not None
    assert checkpoint.next_node == "tool"

    # messages 只用于路由，没有进入 Checkpoint。
    assert "messages" not in checkpoint.state


def test_replaying_node_does_not_duplicate_events(
    tmp_path,
):
    (
        event_store,
        _,
        persistence,
    ) = make_persistence(tmp_path)

    def example_node(state):
        return {
            "messages": [
                SystemMessage(content="same output")
            ],
            "tier": 1,
        }

    wrapped = wrap_function_node(
        node_name="example",
        node=example_node,
        persistence=persistence,
        next_node_resolver=(
            fixed_next_node("exploit")
        ),
    )

    state = make_state()
    config = make_config()

    wrapped(state, config)
    wrapped(state, config)

    events = list(
        event_store.iter_events("thread-1")
    )

    # 一条消息事件 + 一个 Checkpoint。
    assert len(events) == 2

    assert events[0].event_type == (
        EventType.SYSTEM_MESSAGE
    )
    assert events[1].event_type == (
        EventType.CHECKPOINT
    )