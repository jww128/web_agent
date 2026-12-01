"""Bounded RAG progress from committed records; never render query or knowledge text."""

import json
from time import perf_counter

from web_agent.storage.events import EventType
from web_agent.domain.tool_results import tool_failure_kind


_STATUS = {
    "ready": "有效候选", "empty": "空命中", "error": "失败降级", "disabled": "未启用",
    "insufficient_context": "输入不足", "unknown": "结果未知，未重放", "skipped": "跳过",
}
_ERRORS = frozenset({
    "timeout", "service_unavailable", "circuit_open", "invalid_argument", "response_too_large",
    "invalid_response", "http_error", "endpoint_not_found", "invalid_cursor", "rag_unknown", "rag_disabled",
    "invalid_reference", "history_unavailable", "tool_unavailable", "tool_error",
})


def _count(value):
    return value if type(value) is int and 0 <= value <= 1000000 else 0


def _status(value, fallback="状态未知"):
    return _STATUS.get(value, fallback) if isinstance(value, str) else fallback


def _payload(message):
    try:
        value = json.loads(message.content)
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


class RagConsole:
    """Call begin before work, and report only after its Checkpoint has committed."""

    def __init__(self, events, runtime):
        self.events, self.runtime = events, runtime

    def begin(self, thread_id):
        event = self.events.get_latest_event(thread_id)
        return (event.sequence if event is not None else 0, perf_counter())

    def _record(self, thread_id, event_id, event_type):
        event = self.events.get_event(event_id) if event_id else None
        if event is None or event.thread_id != thread_id or event.event_type != event_type:
            return None, {}
        try:
            data = self.events.load_content(event)
            return event, data if isinstance(data, dict) else {}
        except (OSError, ValueError, TypeError):
            return event, {}

    def _emit(self, label, detail, state, mark, *, reused=False, error=None):
        remaining = self.runtime.remaining(state)
        parts = [label, detail]
        if reused:
            parts.append("恢复复用已记录结果")
        if error:
            parts.append("错误 " + (error if isinstance(error, str) and error in _ERRORS else "unclassified_error"))
        parts.append(f"剩余额度 查询 {remaining['query']} / 知识读取 {remaining['knowledge']} / 历史 {remaining['history']}")
        parts.append(f"本次处理 {max(0, perf_counter() - mark[1]) * 1000:.0f} ms")
        print(" · ".join(parts), flush=True)

    def automatic(self, thread_id, state, mark):
        context = state.get("rag_context", {})
        event, data = self._record(thread_id, context.get("batch_event_id"), EventType.RAG_QUERY_FINISHED)
        status = _status(context.get("status"))
        hits = len(data.get("candidates", [])) if isinstance(data.get("candidates"), list) else 0
        shown = len(context.get("displayed_keys", []))
        self._emit("知识自动召回", f"{status} · 候选 {hits} · Situation 完整预览 {shown} · 剔除 {_count(data.get('rejected_hits'))}",
                   state, mark, reused=bool(event and event.sequence <= mark[0]), error=data.get("error_kind"))

    def selection(self, thread_id, state, mark):
        event, data = self._record(thread_id, state.get("rag_context", {}).get("selection_event_id"), EventType.RAG_SELECTION)
        if event:
            keys = data.get("keys", [])
            shown = state.get("rag_context", {}).get("displayed_keys")
            display = str(len(shown)) if isinstance(shown, list) else "未知"
            self._emit("知识选择", f"有效 {len(keys) if isinstance(keys, list) else 0} · 无效 {_count(data.get('rejected'))} · 本次展示 {display}",
                       state, mark, reused=event.sequence <= mark[0])

    def material(self, thread_id, state, messages, mark):
        event, _ = self._record(thread_id, state.get("rag_context", {}).get("prepared_event_id"), EventType.RAG_PREPARED)
        if not event:
            return
        payload = _payload(messages[0]) if messages else {}
        items = payload.get("items", [])
        items = items if isinstance(items, list) else []
        counts = {mode: sum(isinstance(item, dict) and item.get("mode") == mode for item in items)
                  for mode in ("full", "page", "reference")}
        deferred = payload.get("deferred", [])
        self._emit("知识正文准备", f"完整 {counts['full']} · 首屏 {counts['page']} · 引用 {counts['reference']} · "
                   f"待按需读取 {len(deferred) if isinstance(deferred, list) else 0}", state, mark,
                   reused=event.sequence <= mark[0])

    def tools(self, thread_id, state_before, state_after, messages, mark):
        calls = {call["id"]: call for call in state_before["messages"][-1].tool_calls}
        allowed = set(state_before.get("rag_control", {}).get("pending_tools", {}).get("allowed", []))
        for message in messages:
            call = calls.get(getattr(message, "tool_call_id", None))
            if call is None:
                continue
            kind = self.runtime.kind(thread_id, call)
            if kind not in ("query", "knowledge", "history"):
                continue
            saved = self.events.get_by_dedupe_key(thread_id=thread_id, dedupe_key="tool-result:" + call["id"])
            reused = bool(saved and saved.sequence <= mark[0])
            payload = _payload(message)
            data = payload.get("data", {})
            data = data if isinstance(data, dict) else {}
            if call["id"] not in allowed:
                status, error = "未执行，额度不足或工具未开放", "tool_unavailable"
            else:
                error = tool_failure_kind(message)
                status = "失败" if error else "完成"
            if kind == "query":
                label = "知识手动查询"
                status = _status(data.get("status"), status)
                batch, _ = self._record(thread_id, data.get("batch_event_id"), EventType.RAG_QUERY_FINISHED)
                reused = reused or bool(batch and batch.sequence <= mark[0])
                hits = data.get("hits", [])
                status += f" · Situation 完整预览 {len(hits) if isinstance(hits, list) else 0}"
            else:
                label = "知识分页" if kind == "knowledge" else "普通历史分页"
                status += " · 后续页" if call.get("args", {}).get("cursor") else " · 首页"
                if data.get("next_cursor"):
                    status += " · 可继续读取"
            self._emit(label, status, state_after, mark, reused=reused, error=error or data.get("error_kind"))
