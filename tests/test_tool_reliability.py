import json
import os
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.workflow.policy import EXPLOIT_TIER
from web_agent.workflow.routes import exploit_router
from web_agent.tools.packs.browser import tools as browser_tool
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


def test_two_errors_cannot_skip_verification_at_the_stage_limit():
    messages = [
        AIMessage(content="", tool_calls=[{"name": "browser", "args": {}, "id": key}
                                          for key in ("a", "b", "c")]),
        ToolMessage(tool_call_id="a", content="[错误] fixture"),
        ToolMessage(tool_call_id="b", content="[错误] fixture"),
        ToolMessage(tool_call_id="c", content="fixture"),
    ]
    assert exploit_router({
        "messages": messages, "exploit_iteration": EXPLOIT_TIER,
    }) == "verify"
    assert exploit_router({
        "messages": messages, "exploit_iteration": EXPLOIT_TIER - 1,
    }) == "exploit"
    messages[-1] = ToolMessage(tool_call_id="c", content="flag{local_fixture}")
    assert exploit_router({
        "messages": messages, "exploit_iteration": EXPLOIT_TIER - 1,
    }) == "verify"


def test_browser_click_reports_the_selector_after_clicking_once(monkeypatch):
    calls = []
    page = SimpleNamespace(click=lambda selector, **_: calls.append(selector))
    monkeypatch.setattr(browser_tool, "_settle", lambda _: None)
    monkeypatch.setattr(browser_tool, "_visible_text", lambda _: {"text": "Done"})
    result = browser_tool._handle(page, "click", {"selector": "#once", "text": None})
    assert calls == ["#once"]
    assert result["ok"] and result["data"]["target"] == "#once"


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


def test_browser_bounds_serialized_html_and_keeps_late_evidence():
    text = "中\n" * 10000 + "flag{local_fixture}"
    repeated = ["duplicate"] * 500
    raw = "<title>local</title>" + text + "".join(
        f"<!--{item}-->" for item in repeated
    )
    page = SimpleNamespace(content=lambda: raw, url="data:" + text)
    result = browser_tool._handle(page, "read_html", {})
    data = result["data"]
    assert data["flag_found"] == "flag{local_fixture}"
    assert data["zones"]["comments"] == ["duplicate"]
    assert data["truncated"]
    assert len(json.dumps(result, ensure_ascii=False).encode("utf-8")) <= 8192


def test_queued_browser_call_expires_without_dispatch(monkeypatch):
    session = browser_tool._BrowserSession()
    monkeypatch.setattr(browser_tool, "_QUEUE_TIMEOUT", 0.01)
    monkeypatch.setattr(session, "_prepare", lambda _: pytest.fail("expired action dispatched"))
    active = object()
    session._queue.append(active)
    result = session.invoke("click", {})
    assert result["error_kind"] == "queue_timeout"
    assert list(session._queue) == [active]
    assert session._worker is None


def test_late_response_requires_inspection_before_mutation(monkeypatch):
    session = browser_tool._BrowserSession()
    sent = []
    delayed = (browser_tool._result("click"), None)
    inspection = (browser_tool._result("read_text", text="visible"), None)
    responses = iter([delayed, inspection])
    connection = SimpleNamespace(poll=lambda _: True, recv=lambda: next(responses),
                                 send=lambda request: sent.append(request[0]))
    session._worker = SimpleNamespace(connection=connection)
    session._pending_until = 0
    assert session.invoke("click", {})["error_kind"] == "inspection_required"
    assert session.invoke("read_text", {})["ok"]
    assert not session._needs_inspection
    assert sent == ["read_text"]


def test_cleanup_failure_does_not_start_a_second_session(monkeypatch):
    session = browser_tool._BrowserSession()
    original = SimpleNamespace(close=lambda: False)
    session._worker = original
    session._lost = True
    monkeypatch.setattr(browser_tool, "BrowserProcess", lambda *_: pytest.fail("second worker started"))
    assert session.invoke("navigate", {})["error_kind"] == "recovery_failed"
    assert session._worker is original


@pytest.mark.skipif(os.getenv("WEB_AGENT_BROWSER_SMOKE") != "1", reason="requires local Chromium")
def test_local_chromium_click_and_hung_session_recovery(monkeypatch):
    session = browser_tool._BrowserSession()
    browser = browser_tool.make_browser_tool(session)

    def call(action, **args):
        message = browser.invoke({
            "type": "tool_call", "name": "browser", "id": action,
            "args": {"action": action, **args},
        })
        assert message.tool_call_id == action
        return json.loads(message.content)

    html = """<button id="one" onclick="this.textContent = Number(this.textContent) + 1">0</button>"""
    try:
        initial = call("navigate", url="data:text/html," + quote(html))
        assert initial["ok"], initial
        clicked = call("click", selector="#one")
        assert clicked["ok"] and clicked["data"]["text"] == "1"

        old_worker = session._worker
        monkeypatch.setattr(browser_tool, "_ACTION_TIMEOUT", 0.2)
        monkeypatch.setattr(browser_tool, "_RECOVERY_GRACE", 60)
        late_js = "() => new Promise(resolve => setTimeout(() => resolve('late'), 750))"
        assert call("eval", js=late_js)["error_kind"] == "outcome_unknown"
        assert old_worker.connection.poll(10)
        monkeypatch.setattr(browser_tool, "_ACTION_TIMEOUT", 10)
        assert call("click", selector="#one")["error_kind"] == "inspection_required"
        assert call("read_text")["data"]["text"] == "1"
        assert session._worker is old_worker

        monkeypatch.setattr(browser_tool, "_ACTION_TIMEOUT", 0.2)
        assert call("eval", js="() => new Promise(() => {})")["error_kind"] == "outcome_unknown"
        assert call("click", selector="#one")["error_kind"] == "browser_busy"

        session._pending_until = 0
        monkeypatch.setattr(browser_tool, "_ACTION_TIMEOUT", 10)
        blocked = call("click", selector="#one")
        assert blocked["error_kind"] == "navigation_required", blocked
        assert session._worker is not old_worker
        assert old_worker.process._closed
        fresh = call("navigate", url="data:text/html,fresh")
        assert fresh["ok"] and fresh["data"]["text"] == "fresh"
    finally:
        assert session.close()
