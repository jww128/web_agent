from langchain_core.messages import (
    SystemMessage,
    message_to_dict,
)

from web_agent.observability.events import EventRecorder
from web_agent.storage.events import (
    BlobStore,
    EventStore,
    EventType,
)
from web_agent.observability.graph_events import (
    NodeOutputRecorder,
)
from web_agent.domain.state import make_initial_state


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

    events = list(store.iter_events("thread-1"))
    assert [record.event_id for record in records] == [
        event.event_id for event in events
    ]
    assert [event.event_type for event in events] == [
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
    ]
    assert store.load_content(events[0]) == "开始第一轮侦察"
    assert store.load_content(events[1]) == message_to_dict(update["messages"][0])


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

    assert [event.event_id for event in first] == [
        event.event_id for event in replayed
    ]
    assert [event.event_id for event in events] == [
        event.event_id for event in first
    ]
    assert [event.event_type for event in events] == [
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
    ]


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

    first = bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=first_state,
        update=first_update,
    )

    second = bridge.record_update(
        thread_id="thread-1",
        node_name="recon",
        state_before=second_state,
        update=second_update,
    )

    events = list(store.iter_events("thread-1"))

    # 每次执行均保存语义事件与快照，事件身份不同但内容 Blob 可以复用。
    assert [event.event_type for event in events] == [
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
    ]
    assert {event.event_id for event in first}.isdisjoint(
        event.event_id for event in second
    )
    assert first[0].content_ref == second[0].content_ref
    assert first[1].content_ref == second[1].content_ref
