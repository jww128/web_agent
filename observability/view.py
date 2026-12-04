"""Filtered query projection shared by the local HTTP console and offline tests."""
import base64
import hashlib
import json
from pathlib import Path
import sqlite3

from langchain_core.messages import message_to_dict, messages_from_dict

from web_agent.shared.message_privacy import without_reasoning, without_unparsed_tool_calls
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.storage.read_only import ReadOnlyEvents, ReadOnlyTrace, task_summaries


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key not in {"reasoning_content", "invalid_tool_calls"}}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, str) and '"reasoning_content"' in value:
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                return json.dumps(clean(parsed), ensure_ascii=False)
        except (ValueError, RecursionError):
            pass
    return value


def text(value):
    return value if isinstance(value, str) else json.dumps(clean(value), ensure_ascii=False, indent=2)


def integer(value, maximum=10000000):
    result = int(value)
    if not 0 <= result <= maximum:
        raise ValueError("invalid page position")
    return result


class RunView:
    def __init__(self, database_path):
        self.events = ReadOnlyEvents(database_path)
        self.traces = ReadOnlyTrace(Path(database_path).parent / "trace.sqlite3")
        self.codec = _HistoryMessageCodec(self.events)

    def _core_rows(self, query, params=()):
        if not self.events.database_path.is_file():
            return []
        return self.events.rows(query, params)

    def tasks(self, offset=0):
        offset = integer(offset)
        self.traces.rows("SELECT sequence FROM observations LIMIT 1")
        rows = task_summaries(self.events.database_path, None if self.traces.error_type else self.traces.path, offset)
        return {"items": rows[:50], "next_offset": offset + 50 if len(rows) > 50 else None}

    def task(self, thread_id):
        counts = self._core_rows("SELECT event_type,COUNT(*) AS count FROM events WHERE thread_id=? GROUP BY event_type", (thread_id,))
        graph = self.traces.rows("SELECT data_json FROM observations WHERE thread_id=? AND kind='run_started' ORDER BY sequence DESC LIMIT 1", (thread_id,))
        links = self.traces.rows("SELECT COUNT(*) AS count FROM observations WHERE thread_id=? AND kind='model_link'", (thread_id,))
        health = None
        if self.traces.error_type:
            health = {"error_type": self.traces.error_type}
        path = self.events.database_path.parent / "trace-health.json"
        if path.is_file():
            try:
                health = json.loads(path.read_text(encoding="utf-8")[:8192])
            except (OSError, ValueError):
                health = {"error_type": "unreadable_health"}
        return {"thread_id": thread_id, "counts": {row["event_type"]: row["count"] for row in counts},
                "graph": json.loads(graph[0]["data_json"]).get("graph", {}) if graph else {},
                "coverage": "observed" if graph else "legacy", "linked_calls": links[0]["count"] if links else 0,
                "health": health}

    def timeline(self, thread_id, cursor=None, limit=100):
        limit = max(1, min(integer(limit, 200), 200))
        positions = [0, 0]
        if cursor:
            try:
                parsed = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
                if not isinstance(parsed, list) or len(parsed) != 2:
                    raise ValueError
                positions = [integer(value) for value in parsed]
            except Exception:
                raise ValueError("invalid timeline cursor") from None
        core = self._core_rows("SELECT * FROM events WHERE thread_id=? AND sequence>? ORDER BY sequence LIMIT ?",
                               (thread_id, positions[0], limit))
        traces = self.traces.page(thread_id, positions[1], limit)
        combined = []
        for row in core:
            metadata = json.loads(row["metadata_json"])
            kind = row["event_type"]
            item = {"id": "event:" + row["event_id"], "source": 0, "sequence": row["sequence"],
                    "kind": kind, "created_at": row["created_at"], "event_id": row["event_id"],
                    "metadata": clean(metadata)}
            if kind in {"model_call_started", "model_call_finished"}:
                try:
                    data = self.events.load_content(self.events._row_to_event(row))
                    item["metadata"] = {key: data.get(key) for key in
                        ("call_id", "stage", "role", "status", "model_requested", "elapsed_ms", "usage", "estimated_input")}
                    link = self.traces.rows("SELECT node_execution_id FROM observations WHERE thread_id=? AND call_id=? AND kind='model_link' ORDER BY sequence LIMIT 1",
                                            (thread_id, data.get("call_id")))
                    item["node_execution_id"] = link[0]["node_execution_id"] if link else None
                except (OSError, ValueError):
                    item["unavailable"] = True
            combined.append(item)
        for row in traces:
            combined.append({"id": "trace:" + str(row["sequence"]), "source": 1, "sequence": row["sequence"],
                "kind": row["kind"], "created_at": row["created_at"], "metadata": clean(row["data"]),
                "node_execution_id": row["node_execution_id"], "run_id": row["run_id"],
                "call_id": row["call_id"], "tool_call_id": row["tool_call_id"]})
        # Merge journal heads, preserving sequence even if the wall clock moves backwards.
        queues = [[row for row in combined if row["source"] == source] for source in (0, 1)]
        selected = []
        while len(selected) < limit and any(queues):
            source = min((index for index in (0, 1) if queues[index]),
                         key=lambda index: (queues[index][0]["created_at"], index))
            selected.append(queues[source].pop(0))
        for item in selected:
            positions[item["source"]] = max(positions[item["source"]], item["sequence"])
        encoded = base64.urlsafe_b64encode(json.dumps(positions).encode()).decode()
        return {"items": selected, "cursor": encoded, "has_more": len(combined) > limit or len(core) == limit or len(traces) == limit}

    def _start(self, thread_id, call_id):
        rows = self._core_rows("SELECT * FROM events WHERE thread_id=? AND dedupe_key=? LIMIT 1",
                               (thread_id, "model-start:" + call_id))
        if not rows:
            raise LookupError("model call unavailable in selected task")
        event = self.events._row_to_event(rows[0])
        return self.events.load_content(event)

    def calls(self, thread_id, after=0):
        rows = self._core_rows("SELECT * FROM events WHERE thread_id=? AND event_type='model_call_started' AND sequence>? ORDER BY sequence LIMIT 101",
                               (thread_id, integer(after)))
        items = []
        for row in rows[:100]:
            try:
                data = self.events.load_content(self.events._row_to_event(row))
                items.append({key: data.get(key) for key in ("call_id", "stage", "role", "model_requested", "estimated_input")})
            except (OSError, ValueError):
                continue
        return {"items": items, "next_after": rows[99]["sequence"] if len(rows) > 100 else None}

    def _request(self, thread_id, call_id):
        start = self._start(thread_id, call_id)
        payload = json.loads(self.events.blob_store.get_text(start["request_ref"]))
        if not isinstance(payload, dict) or not isinstance(payload.get("message_refs"), list):
            raise ValueError("request projection unavailable")
        return start, payload

    def _message(self, thread_id, reference):
        payload = json.loads(self.events.blob_store.get_text(reference))
        message = messages_from_dict([payload])[0]
        descriptor = message.additional_kwargs.get("history_view")
        message = self.codec.prepare(thread_id=thread_id, message=message)
        if isinstance(descriptor, dict):
            rendered = hashlib.sha256(message.content.encode("utf-8")).hexdigest() if isinstance(message.content, str) else None
            expected = descriptor.get("render_hash") if descriptor.get("version") == 1 else None
            if descriptor.get("version") == 2:
                expected = str(descriptor.get("page_ref", ""))[7:]
            if expected is not None and rendered != expected:
                raise LookupError("recorded history view cannot be reconstructed exactly")
        return clean(message_to_dict(without_reasoning(without_unparsed_tool_calls(message))))

    def call(self, thread_id, call_id, offset=0):
        offset = integer(offset)
        start, request = self._request(thread_id, call_id)
        ends = self._core_rows("SELECT * FROM events WHERE thread_id=? AND dedupe_key=? LIMIT 1", (thread_id, "model-finish:" + call_id))
        finish = None
        if ends:
            try:
                finish = self.events.load_content(self.events._row_to_event(ends[0]))
            except (OSError, ValueError):
                pass
        links = self.traces.rows("SELECT node_execution_id,run_id,data_json FROM observations WHERE thread_id=? AND call_id=? AND kind='model_link' ORDER BY sequence LIMIT 1", (thread_id, call_id))
        manifest = json.loads(links[0]["data_json"]) if links else {
            "coverage": "unavailable" if self.traces.error_type else "legacy", "messages": [], "steps": []}
        messages = []
        for index, ref in enumerate(request["message_refs"][offset:offset + 20], offset):
            try:
                message = self._message(thread_id, ref)
                body = text(message["data"]["content"])
                compared = {"role": message["type"], **{key: message["data"].get(key) for key in
                            ("content", "tool_calls", "tool_call_id", "name")}}
                fingerprint = hashlib.sha256(json.dumps(compared, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                messages.append({"index": index, "role": message["type"], "text": body[:2000],
                                 "length": len(body), "state": "available", "content_hash": fingerprint,
                                 "id": message["data"].get("id")})
            except (OSError, ValueError, LookupError, TypeError, KeyError) as exc:
                messages.append({"index": index, "role": "unknown", "text": "内容不可读取", "state": "missing", "error_type": type(exc).__name__})
        return {"call_id": call_id, "thread_id": thread_id, "start": clean(start), "finish": clean(finish),
                "manifest": clean(manifest), "node_execution_id": links[0]["node_execution_id"] if links else None,
                "run_id": links[0]["run_id"] if links else None, "messages": messages,
                "message_count": len(request["message_refs"]),
                "options_hash": hashlib.sha256(json.dumps(clean(request.get("extra")), sort_keys=True).encode()).hexdigest(),
                "next_offset": offset + 20 if offset + 20 < len(request["message_refs"]) else None}

    def call_part(self, thread_id, call_id, part, index=0, offset=0):
        start, request = self._request(thread_id, call_id)
        if part == "message":
            index = integer(index)
            if index >= len(request["message_refs"]):
                raise ValueError("message index outside request")
            body = text(self._message(thread_id, request["message_refs"][index]))
        elif part == "tools":
            body = text(request.get("tools", []))
        elif part == "options":
            body = text({"extra": request.get("extra"), **{key: start.get(key) for key in
                        ("model_requested", "max_output", "estimated_input", "input_count_method", "summary_ref")}})
        elif part == "response":
            detail = self.call(thread_id, call_id)
            finish = detail["finish"]
            if not finish or not finish.get("response_ref"):
                return {"text": "尚无可读取的结束记录，结果保持未知。", "next_offset": None, "length": 0}
            body = text(self._message(thread_id, finish["response_ref"]))
        else:
            raise ValueError("invalid call part")
        offset = integer(offset, 32 * 1024 * 1024)
        return {"text": body[offset:offset + 20000], "length": len(body),
                "next_offset": offset + 20000 if offset + 20000 < len(body) else None}

    def event(self, thread_id, event_id, offset=0):
        event = self.events.get_event(event_id)
        if event is None or event.thread_id != thread_id:
            raise LookupError("event unavailable in selected task")
        payload = self.events.load_content(event)
        if event.event_type.value == "message_snapshot":
            payload = self._message(thread_id, event.content_ref)
        body = text(clean(payload))
        offset = integer(offset, 32 * 1024 * 1024)
        return {"event_id": event_id, "kind": event.event_type.value, "text": body[offset:offset + 20000],
                "length": len(body), "next_offset": offset + 20000 if offset + 20000 < len(body) else None}
