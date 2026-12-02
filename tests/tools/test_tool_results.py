"""Synthetic result classification and archival contracts only."""
from langchain_core.messages import ToolMessage
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.domain.tool_results import tool_failure_kind


def test_failed_tool_message_encodings():
    messages = [
        ToolMessage(tool_call_id="a", content='{"ok":false,"error":"timed out"}'),
        ToolMessage(tool_call_id="b", content="Tool unavailable", status="error"),
        ToolMessage(tool_call_id="c", content="[错误] legacy result"),
    ]
    assert [tool_failure_kind(message) for message in messages] == [
        "tool_failed", "tool_error", "legacy_error",
    ]


def test_event_records_structured_failure_without_rewriting_message(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    message = ToolMessage(
        id="result", name="browser", tool_call_id="call",
        content='{"ok":false,"error_kind":"queue_timeout","error":"fixture"}',
    )
    result, _ = EventRecorder(store).record_message(thread_id="test", message=message)
    assert result.metadata["status"] == "error"
    assert result.metadata["failure_kind"] == "queue_timeout"
    assert store.load_content(result) == message.content
    assert message.status == "success"
