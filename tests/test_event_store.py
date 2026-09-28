from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from web_agent.event_recorder import EventRecorder
from web_agent.event_store import (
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

    assert len(records) == 1
    assert records[0].event_type == EventType.USER_MESSAGE

    content = store.load_content(records[0])
    assert content == "目标是授权的 CTF 靶场"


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

    assert len(ai_records) == 2
    assert len(tool_records) == 1
    assert len(events) == 3

    assert events[0].event_type == EventType.ASSISTANT_MESSAGE
    assert events[1].event_type == EventType.TOOL_CALL
    assert events[2].event_type == EventType.TOOL_RESULT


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

    assert first[0].event_id == replayed[0].event_id
    assert len(events) == 1