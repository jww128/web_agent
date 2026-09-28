from langchain_core.messages import (
    SystemMessage,
)

from web_agent.event_recorder import EventRecorder
from web_agent.event_store import (
    BlobStore,
    EventStore,
)
from web_agent.graph_event_bridge import (
    NodeOutputRecorder,
)
from web_agent.state import make_initial_state


def make_bridge(tmp_path):
    store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    recorder = EventRecorder(store)
    bridge = NodeOutputRecorder(recorder)

    return store, bridge


def make_state():
    return make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )


def test_record_node_update(tmp_path):
    store, bridge = make_bridge(tmp_path)
    state = make_state()

    update = {
        "messages": [
            SystemMessage(
                content="开始第一轮侦察"
            )
        ]
    }

    records = bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=state,
        update=update,
    )

    assert len(records) == 1

    events = list(store.iter_events("thread-1"))
    assert len(events) == 1
    assert store.load_content(events[0]) == "开始第一轮侦察"


def test_retrying_same_node_update_is_idempotent(
    tmp_path,
):
    store, bridge = make_bridge(tmp_path)
    state = make_state()

    update = {
        "messages": [
            SystemMessage(
                content="开始第一轮侦察"
            )
        ]
    }

    first = bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=state,
        update=update,
    )

    replayed = bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=state,
        update=update,
    )

    events = list(store.iter_events("thread-1"))

    assert first[0].event_id == replayed[0].event_id
    assert len(events) == 1


def test_next_iteration_is_a_new_event(tmp_path):
    store, bridge = make_bridge(tmp_path)

    first_state = make_state()

    second_state = {
        **first_state,
        "recon_iteration": 1,
    }

    first_update = {
        "messages": [
            SystemMessage(content="继续侦察")
        ]
    }

    second_update = {
        "messages": [
            SystemMessage(content="继续侦察")
        ]
    }

    bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=first_state,
        update=first_update,
    )

    bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=second_state,
        update=second_update,
    )

    events = list(store.iter_events("thread-1"))

    # 内容相同，但属于两次不同的合法节点执行。
    assert len(events) == 2