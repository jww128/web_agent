"""Mock lifecycle/transport only; no Playwright, process or browser is started."""
import gc
import importlib
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from web_agent.tools.registry.catalog import ToolRegistry, ToolServices


@pytest.fixture
def browser_module(monkeypatch):
    playwright = ModuleType("playwright")
    playwright.__path__ = []
    api = ModuleType("playwright.sync_api")
    api.Error = type("SyntheticBrowserError", (Exception,), {})
    api.TimeoutError = type("SyntheticBrowserTimeout", (api.Error,), {})
    api.sync_playwright = lambda: pytest.fail("real browser initialization attempted")
    monkeypatch.setitem(sys.modules, "playwright", playwright)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
    name = "web_agent.tools.packs.browser.tools"
    previous = sys.modules.pop(name, None)
    module = importlib.import_module(name)
    monkeypatch.setattr(module, "BrowserProcess", lambda *_: pytest.fail("real process attempted"))
    yield module
    sys.modules.pop(name, None)
    if previous is not None:
        sys.modules[name] = previous


def test_browser_factory_owns_separate_lazy_sessions_and_retires_them(browser_module, monkeypatch):
    sessions = []
    class Session:
        def __init__(self):
            self.closed = 0
            sessions.append(self)
        def close(self):
            self.closed += 1
            return True
        def invoke(self, action, args):
            return {"ok": True, "data": {"session": sessions.index(self)}}
    monkeypatch.setattr(browser_module, "_BrowserSession", Session)
    registry = ToolRegistry()
    first, = registry.load_tools("browser", ToolServices())
    second, = registry.load_tools("browser", ToolServices())
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert set(first.tool_call_schema.model_json_schema()["properties"]) == {"action", "url", "selector", "text", "js", "milliseconds"}
    assert first.invoke({"action": "read_text"})["data"]["session"] == 0
    assert second.invoke({"action": "read_text"})["data"]["session"] == 1
    del first
    gc.collect()
    assert [session.closed for session in sessions] == [1, 0]
    del second
    gc.collect()
    assert [session.closed for session in sessions] == [1, 1]


def test_injected_browser_session_is_not_closed_by_factory(browser_module):
    closed = []
    session = SimpleNamespace(close=lambda: closed.append(True), invoke=lambda *args: {"ok": True})
    tool, = ToolRegistry().load_tools("browser", ToolServices(browser_session=session))
    assert tool.invoke({"action": "read_text"})["ok"]
    del tool
    gc.collect()
    assert closed == []


def test_timeout_keeps_unknown_result_and_does_not_repeat_dispatch(browser_module):
    session = browser_module._BrowserSession()
    sent = []
    connection = SimpleNamespace(send=lambda request: sent.append(request), poll=lambda _: False)
    session._worker = SimpleNamespace(connection=connection, process=SimpleNamespace(is_alive=lambda: True))
    first = session.invoke("read_text", {})
    assert first["error_kind"] == "outcome_unknown" and first["data"]["outcome_unknown"] is True
    session._pending_until = time.monotonic() + 100
    second = session.invoke("read_text", {})
    assert second["error_kind"] == "browser_busy"
    assert sent == [("read_text", {})]


def test_late_result_requires_inspection_and_cleanup_failure_retains_owner(browser_module):
    session = browser_module._BrowserSession()
    sent = []
    session._pending_until = 0
    connection = SimpleNamespace(poll=lambda _: True, recv=lambda: ({"ok": True}, None),
                                 send=lambda value: sent.append(value))
    session._worker = SimpleNamespace(connection=connection, close=lambda: False)
    assert session.invoke("fixture_action", {})["error_kind"] == "inspection_required"
    assert sent == []
    original = session._worker
    session._lost = True
    assert session.invoke("read_text", {})["error_kind"] == "recovery_failed"
    assert session._worker is original and sent == []


def test_queue_expiration_never_dispatches(browser_module, monkeypatch):
    session = browser_module._BrowserSession()
    monkeypatch.setattr(browser_module, "_QUEUE_TIMEOUT", 0)
    monkeypatch.setattr(session, "_prepare", lambda *_: pytest.fail("expired call dispatched"))
    assert session.invoke("read_text", {})["error_kind"] == "queue_timeout"
    assert list(session._queue) == [] and session._worker is None


def test_process_gate_and_cleanup_use_mock_transport_only(monkeypatch):
    from web_agent.tools.executors import browser_process as adapter

    calls = []
    parent = SimpleNamespace(close=lambda: calls.append("parent-close"), poll=lambda _: True,
                             recv=lambda: "isolated", send=lambda value: calls.append(value))
    child = SimpleNamespace(close=lambda: calls.append("child-close"))
    process = SimpleNamespace(pid=123, start=lambda: calls.append("process-start"),
        join=lambda **kwargs: None, is_alive=lambda: False, close=lambda: calls.append("process-close"))
    context = SimpleNamespace(Pipe=lambda: (parent, child), Process=lambda **kwargs: process)
    monkeypatch.setattr(adapter.multiprocessing, "get_context", lambda _: context)
    def absent_group(*args):
        calls.append("group-check")
        raise ProcessLookupError
    monkeypatch.setattr(adapter, "os", SimpleNamespace(name="posix", killpg=absent_group))
    monkeypatch.setattr(adapter, "signal", SimpleNamespace(SIGKILL=9))
    worker = adapter.BrowserProcess(lambda _: pytest.fail("mock process must not run target"))
    assert calls == ["process-start", "child-close"]
    worker.open(1)
    assert calls[-1] == "start" and worker._isolated
    assert worker.close(timeout=0)
    assert "parent-close" in calls and calls[-1] == "process-close"
