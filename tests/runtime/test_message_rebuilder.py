from langchain_core.messages import AIMessage, ToolMessage

from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.runtime.message_rebuilder import MessageRebuilder


def test_ai_and_tool_messages_round_trip(tmp_path):
    store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    recorder = EventRecorder(store)

    ai = AIMessage(
        id="ai-1",
        content="",
        tool_calls=[{
            "id": "call-1",
            "name": "http_request",
            "args": {"url": "http://challenge.local"},
            "type": "tool_call",
        }],
    )
    tool = ToolMessage(
        id="tool-1",
        content="HTTP 200",
        tool_call_id="call-1",
        name="http_request",
        artifact={"status_code": 200},
    )

    recorder.record_message(thread_id="thread-1", message=ai)
    recorder.record_message(thread_id="thread-1", message=tool)

    restored = MessageRebuilder(store).load_messages(
        thread_id="thread-1"
    )

    assert len(restored) == 2
    assert isinstance(restored[0], AIMessage)
    assert restored[0].tool_calls == ai.tool_calls
    assert isinstance(restored[1], ToolMessage)
    assert restored[1].tool_call_id == "call-1"
    assert restored[1].artifact == {"status_code": 200}
