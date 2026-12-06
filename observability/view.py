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
from web_agent.domain.history import _reference
from web_agent.storage.events import EventType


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


def body_text(value):
    """Readable source body, without a message protocol envelope."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(body_text(item) for item in value)
    if isinstance(value, dict):
        if value.get("type") == "text" and isinstance(value.get("text"), str):
            return value["text"]
        return "\n".join(f"{key}: {body_text(item)}" for key, item in clean(value).items())
    return str(value) if value is not None else ""


def text_slice(value, offset):
    offset = integer(offset, 32 * 1024 * 1024)
    value = body_text(clean(value))
    return {"text": value[offset:offset + 20000], "length": len(value),
            "next_offset": offset + 20000 if offset + 20000 < len(value) else None}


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
            elif kind == "tool_call":
                try:
                    declaration = self.events.load_content(self.events._row_to_event(row))
                    item["metadata"]["tool_name"] = declaration.get("name")
                except (OSError, ValueError, TypeError):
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

    def records(self, thread_id, after=0):
        rows = self._core_rows("SELECT * FROM events WHERE thread_id=? AND event_type='model_call_started' AND sequence>? ORDER BY sequence LIMIT 101",
                               (thread_id, integer(after)))
        items = []
        for row in rows[:100]:
            item = {"event_id": row["event_id"], "sequence": row["sequence"], "created_at": row["created_at"]}
            try:
                data = self.events.load_content(self.events._row_to_event(row))
                item.update({key: data.get(key) for key in ("call_id", "stage", "role")})
                if not item["call_id"]:
                    raise ValueError("missing call identity")
            except (OSError, ValueError, TypeError, KeyError):
                item["unavailable"] = True
            items.append(item)
        return {"items": items, "next_after": rows[99]["sequence"] if len(rows) > 100 else None,
                "after": rows[min(len(rows), 100) - 1]["sequence"] if rows else integer(after)}

    def raw(self, thread_id, call_id, part, attempt=1, offset=0):
        if part not in {"request", "response"}:
            raise ValueError("invalid raw part")
        start = self._start(thread_id, call_id)
        attempt, offset = integer(attempt), integer(offset, 32 * 1024 * 1024)
        snapshots = self.traces.rows("SELECT kind,data_json FROM observations WHERE thread_id=? AND call_id=? "
                                    "AND kind IN ('http_request','http_response') ORDER BY sequence", (thread_id, call_id))
        data = [(row["kind"], json.loads(row["data_json"])) for row in snapshots]
        attempts = sorted({item["attempt"] for _, item in data})
        selected = [item for kind, item in data if kind == "http_" + part and item["attempt"] == attempt]
        state, source, redacted = "missing", "not_captured", False
        body = ""
        if selected:
            item = selected[-1]
            state, redacted = item["state"], item.get("redacted", False)
            source = "http_json"
            if state == "captured":
                body = self.events.blob_store.get_text(item["body_ref"])
        capture_state = state
        if not selected or state != "captured":
            # Old records are useful, but are never labelled as wire snapshots.
            source, state = "legacy_projection", "captured"
            if part == "request":
                _, request = self._request(thread_id, call_id)
                messages, size = [], 0
                for index, ref in enumerate(request["message_refs"]):
                    try:
                        message = self._message(thread_id, ref)
                    except (OSError, ValueError, TypeError, LookupError, KeyError):
                        message = {"index": index, "unavailable": True}
                        state = "incomplete"
                    size += len(json.dumps(message, ensure_ascii=False).encode("utf-8"))
                    if size > 32 * 1024 * 1024:
                        raise ValueError("legacy projection exceeds viewer limit")
                    messages.append(message)
                body = text({"messages": messages, "tools": clean(request.get("tools", [])), "extra": clean(request.get("extra")),
                             "model_requested": start.get("model_requested"), "max_output": start.get("max_output")})
            else:
                source = "model_projection"
                rows = self._core_rows("SELECT * FROM events WHERE thread_id=? AND dedupe_key=? LIMIT 1", (thread_id, "model-finish:" + call_id))
                finish = self.events.load_content(self.events._row_to_event(rows[0])) if rows else None
                if finish and finish.get("response_ref"):
                    body = text(self._message(thread_id, finish["response_ref"]))
                else:
                    state = "pending" if not finish else "missing"
        return {"source": source, "state": state, "capture_state": capture_state, "redacted": redacted, "attempt": attempt, "attempts": attempts or [1],
                "text": body[offset:offset + 20000], "length": len(body),
                "next_offset": offset + 20000 if offset + 20000 < len(body) else None}

    def _request(self, thread_id, call_id):
        start = self._start(thread_id, call_id)
        payload = json.loads(self.events.blob_store.get_text(start["request_ref"]))
        if not isinstance(payload, dict) or not isinstance(payload.get("message_refs"), list):
            raise ValueError("request projection unavailable")
        return start, payload

    def _message(self, thread_id, reference):
        payload = json.loads(self.events.blob_store.get_text(reference))
        return self._decode_message(thread_id, payload)

    def _decode_message(self, thread_id, payload):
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
                                 "has_sources": bool(message["data"].get("additional_kwargs", {}).get("history_reference")
                                                     or message["data"].get("additional_kwargs", {}).get("history_sources")),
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

    def _tool_rows(self, thread_id, tool_call_id):
        # IDs are exact occurrences within a thread, never matched by name/time.
        rows = self._core_rows("SELECT * FROM events WHERE thread_id=? AND event_type='tool_call' "
                               "AND json_extract(metadata_json,'$.tool_call_id')=? ORDER BY sequence LIMIT 3",
                               (thread_id, tool_call_id))
        results = self._core_rows("SELECT * FROM events WHERE thread_id=? AND dedupe_key=? LIMIT 1",
                                  (thread_id, "tool-result:" + tool_call_id))
        return rows, results

    def tool(self, thread_id, tool_call_id, offset=0, *, expected_name=None, expected_message_id=None, literal=False):
        if not isinstance(tool_call_id, str) or not tool_call_id:
            raise ValueError("tool occurrence required")
        rows, results = self._tool_rows(thread_id, tool_call_id)
        if not rows and not results and expected_name is None:
            raise LookupError("tool occurrence unavailable")
        declarations = [self.events.load_content(self.events._row_to_event(row)) for row in rows]
        if not all(isinstance(item, dict) for item in declarations):
            raise ValueError("invalid tool declaration")
        names = {item.get("name") for item in declarations}
        metadata = json.loads(results[0]["metadata_json"]) if results else {}
        if not isinstance(metadata, dict):
            raise ValueError("invalid tool result metadata")
        name = expected_name or (declarations[0].get("name") if declarations else metadata.get("tool_name"))
        ambiguous = len(rows) > 1 or any(item != name for item in names)
        if rows and expected_message_id and json.loads(rows[0]["metadata_json"]).get("message_id") != expected_message_id:
            ambiguous = True
        data = None
        if results and not ambiguous:
            result = self.events._row_to_event(results[0])
            if (result.event_type != EventType.TOOL_RESULT or metadata.get("tool_call_id") != tool_call_id
                    or metadata.get("tool_name") != name):
                ambiguous = True
            else:
                data = self.events.load_content(result)
        # A historical payload must be expanded by its recorded history descriptor.
        if isinstance(data, dict) and "history_reference" in data:
            from langchain_core.messages import ToolMessage
            message = ToolMessage(content="", tool_call_id=tool_call_id, name=name, additional_kwargs=data)
            data = self._decode_message(thread_id, message_to_dict(message))["data"]["content"]
        elif isinstance(data, (str, list)):
            from langchain_core.messages import ToolMessage
            data = without_reasoning(ToolMessage(content=data, tool_call_id=tool_call_id, name=name)).content
        if literal and data is not None:
            data = text(clean(data))
        return {"tool_call_id": tool_call_id, "name": name,
                "args": clean(declarations[0].get("args", {})) if declarations and not ambiguous else None,
                "state": "unknown" if ambiguous or not results else metadata.get("status", "unknown"),
                "available": data is not None and not ambiguous,
                **text_slice(data if data is not None else "结果尚未记录或无法精确关联。", offset)}

    def call_tools(self, thread_id, call_id, offset=0):
        detail = self.call(thread_id, call_id)
        finish = detail["finish"]
        if not finish or not finish.get("response_ref"):
            return {"items": [], "next_offset": None, "state": "pending" if not finish else "unavailable"}
        response = self._message(thread_id, finish["response_ref"])["data"]
        calls = response.get("tool_calls", [])
        if not isinstance(calls, list) or not all(isinstance(item, dict) for item in calls):
            raise ValueError("invalid tool calls")
        offset = integer(offset)
        ids = [item.get("id") for item in calls]
        items = []
        for index, item in enumerate(calls[offset:offset + 20], offset):
            key = item.get("id")
            valid = bool(key) and ids.count(key) == 1 and bool(item.get("name"))
            try:
                result = self.tool(thread_id, key, expected_name=item["name"], expected_message_id=response.get("id")) if valid else None
            except (OSError, ValueError, LookupError, TypeError, KeyError):
                result = {"available": False, "state": "unknown", "text": "结果不可读取。", "next_offset": None}
            items.append({"index": index, "tool_call_id": key, "name": item.get("name"),
                          "args": clean(item.get("args", {})), "result": result})
        return {"items": items, "next_offset": offset + 20 if offset + 20 < len(calls) else None, "state": "recorded"}

    def raw_tool(self, thread_id, call_id, index=0, offset=0):
        detail = self.call(thread_id, call_id)
        finish = detail["finish"]
        if not finish or not finish.get("response_ref"):
            raise LookupError("no recorded tool declaration")
        response = self._message(thread_id, finish["response_ref"])["data"]
        calls = response.get("tool_calls", [])
        index = integer(index)
        if index >= len(calls):
            raise ValueError("invalid tool index")
        call = calls[index]
        if not call.get("id") or sum(item.get("id") == call["id"] for item in calls) != 1:
            raise LookupError("ambiguous tool occurrence")
        return self.tool(thread_id, call["id"], offset, expected_name=call.get("name"),
                         expected_message_id=response.get("id"), literal=True)

    def _source_start(self, thread_id, call_id, origin):
        start, request = self._request(thread_id, call_id)
        rows = self._core_rows("SELECT sequence FROM events WHERE thread_id=? AND dedupe_key=? LIMIT 1",
                               (thread_id, "model-start:" + call_id))
        if origin == "summary":
            references = [start["summary_ref"]] if start.get("summary_ref") else []
        else:
            if not origin.startswith("message:"):
                raise ValueError("invalid source origin")
            index = integer(origin[8:])
            if index >= len(request["message_refs"]):
                raise ValueError("invalid message index")
            payload = json.loads(self.events.blob_store.get_text(request["message_refs"][index]))
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
                raise ValueError("invalid source message")
            metadata = payload["data"].get("additional_kwargs", {})
            if not isinstance(metadata, dict):
                raise ValueError("invalid source metadata")
            references = ([metadata["history_reference"]] if metadata.get("history_reference")
                          else metadata.get("history_sources", []))
        return [_reference(ref) for ref in references], rows[0]["sequence"]

    @staticmethod
    def _source_children(available):
        refs = list(available.sources)
        if available.message:
            version = available.message.additional_kwargs.get("summary_version", {})
            previous = version.get("previous_summary") if isinstance(version, dict) else None
            if previous and _reference(previous) not in refs:
                refs.append(_reference(previous))
        return refs

    def source(self, thread_id, call_id, origin="summary", path="", offset=0, mode="body", item=0, sources_offset=0):
        refs, boundary = self._source_start(thread_id, call_id, origin)
        if not path:
            offset = integer(offset)
            return {"items": [{"reference": ref.to_dict(), "path": str(index)}
                              for index, ref in enumerate(refs[offset:offset + 20], offset)],
                    "next_offset": offset + 20 if offset + 20 < len(refs) else None}
        steps = path.split(".")
        if len(steps) > 16:
            raise ValueError("source chain too deep")
        available = None
        for step in steps:
            index = integer(step)
            if index >= len(refs):
                raise LookupError("source path unavailable")
            available = self.codec.archives.read_available(thread_id=thread_id, reference=refs[index], end_sequence=boundary)
            refs = self._source_children(available)
        if available.message is None:
            return {"state": "missing", "reason": available.reason, "reference": available.reference.to_dict(),
                    "sources": [], "next_offset": None, "text": "来源不可读取。"}
        message = without_reasoning(without_unparsed_tool_calls(available.message))
        version = message.additional_kwargs.get("summary_version", {})
        archive_id = version.get("input_archive_event_id") if isinstance(version, dict) else None
        if mode == "window":
            event = self.events.get_event(archive_id) if archive_id else None
            if (event is None or event.thread_id != thread_id or event.event_type != EventType.MESSAGE_ARCHIVE
                    or event.sequence > boundary):
                raise LookupError("source window unavailable")
            window = self.events.load_content(event)
            manifest = json.loads(self.events.blob_store.get_text(window["source_context_ref"]))
            if not isinstance(manifest, dict):
                raise ValueError("invalid source window index")
            index = integer(item)
            prefix_ids, entries, recent_ids = window["prefix_ids"], window["entries"], window["recent_ids"]
            window_ids = [*prefix_ids, *(entry["message_id"] for entry in entries), *recent_ids]
            window_refs = manifest.get("message_refs")
            if (window.get("schema_version") != 1 or manifest.get("schema_version") != 1
                    or not isinstance(window_refs, list) or len(window_refs) != len(window_ids)):
                raise ValueError("invalid source window")
            if index >= len(window_refs):
                raise ValueError("window message unavailable")
            raw = json.loads(self.events.blob_store.get_text(window_refs[index]))
            if raw["data"].get("id") != window_ids[index]:
                raise ValueError("source window message identity mismatch")
            prefix, compressed = len(prefix_ids), len(entries)
            ref = raw["data"].get("additional_kwargs", {}).get("history_reference")
            if prefix <= index < prefix + compressed:
                ref = {"archive_event_id": event.event_id, "message_id": window_ids[index]}
            if ref is not None:
                original = self.codec.archives.read_available(thread_id=thread_id, reference=_reference(ref), end_sequence=boundary)
                if original.message is None:
                    raise LookupError("source window message unavailable")
                payload = clean(message_to_dict(without_reasoning(without_unparsed_tool_calls(original.message))))
            else:
                payload = self._decode_message(thread_id, raw)
            return {"state": "available", "role": payload["type"], "item": index,
                    "segment": "固定前缀" if index < prefix else "被压缩段" if index < prefix + compressed else "保留段",
                    "next_item": index + 1 if index + 1 < len(window_refs) else None,
                    **text_slice(payload["data"]["content"], offset)}
        if mode != "body":
            raise ValueError("invalid source mode")
        sources_offset = integer(sources_offset)
        previous = version.get("previous_summary") if isinstance(version, dict) else None
        return {"state": "available", "reference": available.reference.to_dict(), "role": message.type,
                "window_available": bool(archive_id),
                "sources": [{"reference": ref.to_dict(), "path": path + "." + str(index),
                             "label": "上一版摘要" if previous == ref.to_dict() else "直接来源"}
                            for index, ref in enumerate(refs[sources_offset:sources_offset + 20], sources_offset)],
                "next_sources_offset": sources_offset + 20 if sources_offset + 20 < len(refs) else None,
                **text_slice(message.content, offset)}
