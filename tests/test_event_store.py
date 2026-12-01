from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    message_to_dict,
)

from web_agent.observability.events import EventRecorder
from web_agent.storage.events import (
    BlobStore,
    EventStore,
    EventType,
)


def make_recorder(tmp_path):
    store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    return store, EventRecorder(store)


def test_record_human_message(tmp_path):
    store, recorder = make_recorder(tmp_path)

    message = HumanMessage(
        id="human-001",
        content="目标是授权的 CTF 靶场",
    )

    records = recorder.record_message(
        thread_id="thread-1",
        message=message,
    )

    assert [record.event_type for record in records] == [
        EventType.USER_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
    ]

    content = store.load_content(records[0])
    assert content == "目标是授权的 CTF 靶场"
    assert store.load_content(records[1]) == message_to_dict(message)


def test_record_ai_tool_call_and_result(tmp_path):
    store, recorder = make_recorder(tmp_path)

    ai_message = AIMessage(
        id="ai-001",
        content="",
        tool_calls=[
            {
                "id": "call-001",
                "name": "http_request",
                "args": {
                    "url": "http://challenge.local",
                },
                "type": "tool_call",
            }
        ],
    )

    ai_records = recorder.record_message(
        thread_id="thread-1",
        message=ai_message,
    )

    tool_message = ToolMessage(
        id="tool-message-001",
        tool_call_id="call-001",
        name="http_request",
        content={
            "ok": True,
            "status_code": 200,
        },
    )

    tool_records = recorder.record_message(
        thread_id="thread-1",
        message=tool_message,
    )

    events = list(store.iter_events("thread-1"))

    assert [record.event_type for record in ai_records] == [
        EventType.ASSISTANT_MESSAGE,
        EventType.TOOL_CALL,
        EventType.MESSAGE_SNAPSHOT,
    ]
    assert [record.event_type for record in tool_records] == [
        EventType.TOOL_RESULT,
        EventType.MESSAGE_SNAPSHOT,
    ]
    assert [event.event_type for event in events] == [
        EventType.ASSISTANT_MESSAGE,
        EventType.TOOL_CALL,
        EventType.MESSAGE_SNAPSHOT,
        EventType.TOOL_RESULT,
        EventType.MESSAGE_SNAPSHOT,
    ]
    assert store.load_content(ai_records[-1]) == message_to_dict(ai_message)
    assert store.load_content(tool_records[-1]) == message_to_dict(tool_message)
    assert ai_records[1].metadata["tool_call_id"] == "call-001"
    assert tool_records[0].metadata["tool_call_id"] == "call-001"


def test_replaying_message_does_not_duplicate_events(
    tmp_path,
):
    store, recorder = make_recorder(tmp_path)

    message = HumanMessage(
        id="human-001",
        content="same message",
    )

    first = recorder.record_message(
        thread_id="thread-1",
        message=message,
    )

    replayed = recorder.record_message(
        thread_id="thread-1",
        message=message,
    )

    events = list(store.iter_events("thread-1"))

    # 语义事件和消息快照都必须复用原事件身份。
    assert [event.event_id for event in first] == [
        event.event_id for event in replayed
    ]
    assert [event.event_id for event in events] == [
        event.event_id for event in first
    ]
    assert [event.event_type for event in events] == [
        EventType.USER_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
    ]
