"""Stateful browser tool with bounded output and recoverable Playwright sessions."""

import atexit
from collections import deque
import json
import threading
import time
from typing import Annotated, Optional

from langchain.tools import tool
from playwright.sync_api import Error, TimeoutError as PlaywrightTimeout, sync_playwright

from web_agent.tools._browser_process import BrowserProcess
from web_agent.tools.compress import FLAG_RE, _extract_zones

_QUEUE_TIMEOUT = 15
_ACTION_TIMEOUT = 90
_STARTUP_TIMEOUT = 30
_RECOVERY_GRACE = 5
_INSPECTIONS = {"read_text", "read_html"}
_ACTIONS = _INSPECTIONS | {"navigate", "click", "type", "press", "eval", "wait", "back"}
_TEXT_LIMITS = {
    "action": 64, "url": 768, "title": 384, "target": 512, "selector": 512,
    "key": 128, "text": 2400, "result": 1200, "page_warning": 384, "flag_found": 384,
}
_TRANSPORT_ERRORS = (EOFError, OSError)


def _clip(text, limit):
    """Keep the UTF-8 size of the serialized value within its field budget."""
    prefix = text[:limit].encode("utf-8", errors="replace").decode("utf-8")
    if len(json.dumps(prefix, ensure_ascii=False).encode("utf-8")) <= limit:
        return prefix
    lo, hi = 0, len(prefix)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        size = len(json.dumps(prefix[:mid], ensure_ascii=False).encode("utf-8"))
        if size <= limit:
            lo = mid
        else:
            hi = mid - 1
    return prefix[:lo]


def _result(action, *, error="", kind=None, **data):
    truncated = False
    data = {"action": action, **data}
    for key, limit in _TEXT_LIMITS.items():
        value = data.get(key)
        if isinstance(value, str):
            data[key] = _clip(value, limit)
            truncated |= data[key] != value
    if "zones" in data:
        bounded = {}
        for zone, values in data["zones"].items():
            unique = list(dict.fromkeys(value.strip() for value in values if value.strip()))
            items = [_clip(value, 160) for value in unique[:4]]
            if items:
                bounded[zone] = items
            truncated |= items != unique
        data["zones"] = bounded
    detail = _clip(error, 480)
    if truncated or detail != error:
        data["truncated"] = True
    result = {"ok": kind is None, "tool": "browser", "data": data, "error": detail}
    if kind is not None:
        result["error_kind"] = kind
    return result


def _flag(text):
    match = FLAG_RE.search(text)
    return match.group(0) if match else None


def _settle(page):
    try:
        page.wait_for_load_state("domcontentloaded", timeout=8000)
    except PlaywrightTimeout:
        pass


def _visible_text(page):
    text = page.inner_text("body", timeout=8000)
    return {"url": page.url, "title": page.title(), "text": text, "flag_found": _flag(text)}


def _after_action(page, action, **data):
    try:
        _settle(page)
        data.update(_visible_text(page))
    except Error as exc:
        data["page_warning"] = f"操作已完成，页面状态读取失败：{exc}"
    return _result(action, **data)


def _handle(page, action, args):
    if action == "navigate":
        response = page.goto(args["url"], timeout=30000, wait_until="domcontentloaded")
        return _after_action(page, action, status=response.status if response else None)
    if action == "click":
        selector, text = args["selector"], args["text"]
        if selector:
            page.click(selector, timeout=10000)
        else:
            page.get_by_text(text, exact=False).first.click(timeout=10000)
        return _after_action(page, action, target=selector or text)
    if action == "type":
        value = args["text"] or ""
        page.fill(args["selector"], value, timeout=10000)
        return _result(action, selector=args["selector"], input_length=len(value))
    if action == "press":
        key = args["text"] or "Enter"
        page.keyboard.press(key)
        return _after_action(page, action, key=key)
    if action == "read_text":
        return _result(action, **_visible_text(page))
    if action == "read_html":
        html = page.content()
        zones = _extract_zones(html)
        return _result(action, url=page.url, html_size=len(html), text=zones.pop("text"),
                       flag_found=_flag(html), zones=zones)
    if action == "eval":
        value = str(page.evaluate(args["js"]))
        return _result(action, result=value, flag_found=_flag(value))
    if action == "wait":
        page.wait_for_timeout(args["milliseconds"])
        return _result(action, waited_ms=args["milliseconds"])
    page.go_back(wait_until="domcontentloaded")
    return _after_action(page, action)


def _serve(connection):
    started = False
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            connection.send(None)
            started = True
            while True:
                action, args = connection.recv()
                state = None
                try:
                    result = _handle(page, action, args)
                except Error as exc:
                    if action in _INSPECTIONS or action == "wait":
                        kind = "execution_timeout" if isinstance(exc, PlaywrightTimeout) else "execution_failed"
                    else:
                        kind = "outcome_unknown"
                        state = "inspect"
                    result = _result(action, kind=kind, error=f"{type(exc).__name__}: {exc}",
                                     **({"outcome_unknown": True} if state else {}))
                if page.is_closed() or not browser.is_connected():
                    state = "lost"
                connection.send((result, state))
                if state == "lost":
                    return
    except _TRANSPORT_ERRORS:
        return
    except Exception as exc:
        # A startup exception is returned before the first action is sent.
        # After startup, an unexpected worker exit is treated as an unknown outcome.
        if not started:
            connection.send(_clip(f"{type(exc).__name__}: {exc}", 480))


class _BrowserSession:
    def __init__(self):
        self._condition = threading.Condition()
        self._queue = deque()
        self._worker = None
        self._pending_until = None
        self._needs_inspection = False
        self._needs_navigation = False
        self._lost = False

    def close(self):
        if self._worker is not None:
            try:
                if self._worker.close():
                    self._worker = None
            except Exception:
                # Retain ownership and refuse replacement if retirement is unconfirmed.
                return False
        return self._worker is None

    def _prepare(self, action):
        if self._pending_until is not None:
            try:
                if self._worker.connection.poll(0):
                    _, state = self._worker.connection.recv()
                    self._lost = state == "lost"
                elif self._worker.process.is_alive() and time.monotonic() < self._pending_until:
                    return _result(action, kind="browser_busy", error="上一操作仍在执行，结果未知")
                else:
                    self._lost = True
            except _TRANSPORT_ERRORS:
                self._lost = True
            self._pending_until = None
            self._needs_inspection = True

        if self._lost:
            if not self.close():
                return _result(action, kind="recovery_failed", error="旧浏览器尚未确认退出，无法重建")
            self._lost = False
            self._needs_inspection = False
            self._needs_navigation = True

        if self._worker is None:
            try:
                self._worker = BrowserProcess(_serve)
                self._worker.open(_STARTUP_TIMEOUT)
                if not self._worker.connection.poll(_STARTUP_TIMEOUT):
                    raise TimeoutError("等待浏览器启动超时")
                error = self._worker.connection.recv()
                if error is not None:
                    raise RuntimeError(error)
            except Exception as exc:
                self._lost = self._worker is not None
                return _result(action, kind="initialization_failed", error=f"浏览器初始化失败：{exc}")

        if self._needs_inspection:
            if action not in _INSPECTIONS:
                return _result(action, kind="inspection_required",
                               error="上一操作结果未知，请先用 read_text 或 read_html 核对页面")
        elif self._needs_navigation and action != "navigate":
            return _result(action, kind="navigation_required",
                           error="浏览器会话已重建为空白页，请显式调用 navigate")
        return None

    def invoke(self, action, args):
        deadline = time.monotonic() + _QUEUE_TIMEOUT
        ticket = object()
        with self._condition:
            self._queue.append(ticket)
            ready = self._condition.wait_for(
                lambda: self._queue[0] is ticket, timeout=max(0, deadline - time.monotonic()),
            )
            if not ready or time.monotonic() >= deadline:
                self._queue.remove(ticket)
                self._condition.notify_all()
                return _result(action, kind="queue_timeout", error="浏览器排队超时，操作未执行")
        try:
            blocked = self._prepare(action)
            if blocked is not None:
                return blocked

            connection = self._worker.connection
            try:
                connection.send((action, args))
                if not connection.poll(_ACTION_TIMEOUT):
                    self._pending_until = time.monotonic() + _RECOVERY_GRACE
                    return _result(action, kind="outcome_unknown", outcome_unknown=True,
                                   error="等待浏览器操作超时，动作结果未知")
                result, state = connection.recv()
            except _TRANSPORT_ERRORS:
                self._lost = True
                return _result(action, kind="outcome_unknown", outcome_unknown=True,
                               error="执行期间浏览器失联，动作结果未知")

            self._lost = state == "lost"
            if state == "inspect":
                self._needs_inspection = True
            if result["ok"]:
                if action in _INSPECTIONS:
                    self._needs_inspection = False
                elif action == "navigate":
                    self._needs_navigation = False
            elif action in _INSPECTIONS and self._needs_inspection:
                # An unreadable page cannot clear the recovery gate.
                self._lost = True
            return result
        finally:
            with self._condition:
                self._queue.popleft()
                self._condition.notify_all()


_session = _BrowserSession()
atexit.register(_session.close)


@tool
def browser(
    action: Annotated[str, "操作: navigate(跳转) / click(点击) / type(输入) / press(按键) / read_text(读可见文本) / read_html(读HTML) / eval(执行JS) / wait(等待) / back(后退)"],
    url: Annotated[Optional[str], "navigate 时填目标 URL"] = None,
    selector: Annotated[Optional[str], "click/type 用的 CSS 选择器"] = None,
    text: Annotated[Optional[str], "type/press 时填输入，click 时可按文本匹配"] = None,
    js: Annotated[Optional[str], "eval 时填 JavaScript"] = None,
    milliseconds: Annotated[Optional[int], "wait 的等待毫秒数"] = 500,
) -> dict:
    """在同一浏览器会话内操作页面。超时后按提示检查页面，重建后用 navigate 打开目标。"""
    action = action.lower()
    required = {"navigate": url, "click": selector or text, "type": selector, "eval": js}
    if action not in _ACTIONS:
        return _result(action, kind="invalid_argument", error="未知浏览器操作")
    if action in required and not required[action]:
        return _result(action, kind="invalid_argument", error="缺少该操作所需的参数")
    if action == "wait" and milliseconds is not None and milliseconds < 0:
        return _result(action, kind="invalid_argument", error="等待时间必须是非负毫秒数")
    return _session.invoke(action, {"url": url, "selector": selector, "text": text,
                                    "js": js, "milliseconds": 500 if milliseconds is None else milliseconds})
