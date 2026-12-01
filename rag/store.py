"""Immutable RAG batches, choices and prepared views over existing event storage."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _reference
from web_agent.storage.history.pages import render_page
from web_agent.storage.checkpoint import _source_checkpoint
from web_agent.storage.events import EventStore, EventType
from web_agent.rag.client import RagClient, _METADATA, _PARTS, _valid_hit
from web_agent.rag.query import build_rag_query
from web_agent.domain.tool_results import RESULT_LIMIT


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _size(value):
    return len(_json(value).encode("utf-8"))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("RAG operation identity must be a nonempty string")
    return value


def _branch(state):
    control = state.get("branch_control", {})
    return _text(control.get("branch_id", "root"))


def _context(state):
    value = state.get("rag_context", {})
    if not isinstance(value, dict):
        raise ValueError("invalid RAG context")
    return deepcopy(value)


def _provided(state, branch_id):
    control = state.get("rag_control", {})
    if not isinstance(control, dict):
        raise ValueError("invalid RAG control")
    if control.get("branch_id") != branch_id:
        return set()
    values = control.get("provided_versions", [])
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("invalid provided RAG versions")
    return set(values)


@dataclass(frozen=True, slots=True)
class RagBatch:
    request_event_id: str
    event_id: str | None
    branch_id: str
    status: str
    candidates: tuple[dict, ...] = ()

    def as_update(self):
        return {"rag_context": {
            "request_event_id": self.request_event_id, "batch_event_id": self.event_id,
            "branch_id": self.branch_id, "status": self.status,
            "selection_event_id": None, "prepared_event_id": None,
        }}


@dataclass(frozen=True, slots=True)
class RagSelection:
    event_id: str
    keys: tuple[str, ...]
    rejected: int
    context: dict

    def as_update(self):
        return {"rag_context": {**deepcopy(self.context), "selection_event_id": self.event_id,
                                 "prepared_event_id": None}}


@dataclass(frozen=True, slots=True)
class PreparedKnowledge:
    event_id: str
    selection_event_id: str
    branch_id: str
    payload: dict
    provided_versions: tuple[str, ...]

    def as_update(self, state):
        context = _context(state)
        if context.get("selection_event_id") != self.selection_event_id or _branch(state) != self.branch_id:
            raise ValueError("prepared knowledge does not match active selection")
        control = deepcopy(state.get("rag_control", {}))
        versions = _provided(state, self.branch_id) | set(self.provided_versions)
        control.update(branch_id=self.branch_id, provided_versions=sorted(versions))
        references = [item["reference"] for item in self.payload["items"]]
        message = HumanMessage(
            id="rag-material:" + self.event_id, content=_json(self.payload),
            additional_kwargs={"rag_kind": "selected", "rag_selection_event_id": self.selection_event_id,
                               "history_sources": references},
        )
        return {"rag_context": {**context, "prepared_event_id": self.event_id}, "rag_control": control,
                "messages": [message] if self.payload["items"] or self.payload["deferred"] else []}


class RagKnowledgeStore:
    """The caller commits returned state updates through NodePersistence/Checkpoint.

    No graph, model or service is initialized here. The query client is injected.
    Requests for one thread must be serialized, matching the existing runner.
    """

    def __init__(self, events: EventStore):
        self.events = events
        self.archives = _HistoryArchiveStore(events)

    def _record(self, thread_id, event_id, kind, end_sequence=None):
        event = self.events.get_event(event_id)
        if (event is None or event.thread_id != thread_id or event.event_type != kind
                or end_sequence is not None and event.sequence > end_sequence):
            raise ValueError("RAG record is outside the expected task or committed range")
        return event, self.events.load_content(event)

    def _require_latest(self, thread_id, checkpoint):
        latest = self.events.get_latest_event(thread_id, event_type=EventType.CHECKPOINT)
        if latest is None or latest.event_id != checkpoint.event_id:
            raise ValueError("new RAG operation requires the latest committed checkpoint")

    def _read_card(self, thread_id, candidate, end_sequence):
        ref = _reference(candidate["reference"])
        archived = self.archives.read_available(thread_id=thread_id, reference=ref, end_sequence=end_sequence)
        if archived.message is None or not isinstance(archived.message, HumanMessage):
            raise ValueError("RAG record version is unavailable")
        record = json.loads(archived.message.content)
        if (not isinstance(record, dict) or _digest(record) != candidate["snapshot_hash"]
                or record.get("identity_hash") != candidate["identity_hash"]
                or record.get("record_hash") != candidate["record_hash"]
                or archived.message.additional_kwargs.get("rag_record") != candidate["snapshot_hash"]):
            raise ValueError("RAG archived version does not match the candidate")
        return record

    def _batch(self, thread_id, event_id, end_sequence=None):
        event, data = self._record(thread_id, event_id, EventType.RAG_QUERY_FINISHED, end_sequence)
        _, started = self._record(thread_id, data["request_event_id"], EventType.RAG_QUERY_STARTED,
                                  event.sequence - 1)
        if started != data["binding"]:
            raise ValueError("RAG batch does not match its request")
        for index, candidate in enumerate(data["candidates"], 1):
            if candidate["key"] != f"K{index}":
                raise ValueError("invalid RAG candidate numbering")
            self._read_card(thread_id, candidate, event.sequence - 1)
        return RagBatch(data["request_event_id"], event.event_id, data["binding"]["branch_id"],
                        data["status"], tuple(deepcopy(data["candidates"])))

    def query_once(self, *, thread_id: str, request_key: str, checkpoint_event_id: str,
                   client: RagClient, query: str | None = None, limit: int = 5,
                   category: str | None = None) -> RagBatch:
        """Fix source/config before I/O; finished results replay, started-only stays unknown."""
        checkpoint = _source_checkpoint(self.events, thread_id, checkpoint_event_id)
        state = self.events.load_content(checkpoint)["state"]
        prepared = build_rag_query(state, client.settings) if query is None else None
        if query is not None and not isinstance(query, str):
            raise ValueError("RAG query must be a string")
        binding = {
            "schema_version": 1, "request_key": _text(request_key),
            "checkpoint_event_id": checkpoint.event_id, "branch_id": _branch(state),
            "round": state.get("tier", 0), "mode": "automatic" if query is None else "manual",
            "query": prepared.text if prepared is not None else query, "limit": limit,
            "category": client.settings.category if category is None else category,
            "settings": asdict(client.settings),
        }
        # EventStore's legacy default=str must not silently alter operation bindings.
        _json(binding).encode("utf-8")
        key = "rag-query:" + _digest(request_key)
        started = self.events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=key + ":start")
        finished = self.events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=key + ":finish")
        if started is not None:
            if started.event_type != EventType.RAG_QUERY_STARTED or self.events.load_content(started) != binding:
                raise ValueError("RAG request identity collision")
            if finished is not None:
                return self._batch(thread_id, finished.event_id)
            return RagBatch(started.event_id, None, binding["branch_id"], "unknown")
        if finished is not None:
            raise ValueError("RAG finished request has no start record")
        self._require_latest(thread_id, checkpoint)
        started = self.events.append(thread_id=thread_id, event_type=EventType.RAG_QUERY_STARTED,
                                     dedupe_key=key + ":start", content=binding)
        result = None if prepared is not None and prepared.status == "insufficient_context" else client.query(
            binding["query"], limit=limit, category=binding["category"])
        candidates, versions = [], set()
        if result is not None:
            if (result.status not in ("ready", "empty", "error", "disabled")
                    or bool(result.hits) != (result.status == "ready")
                    or len(result.hits) > limit or any(not _valid_hit(hit) for hit in result.hits)):
                raise ValueError("RAG client returned an invalid result")
            for hit in result.hits:
                record = {field: hit[field] for field in (*_METADATA, *_PARTS)}
                version = _digest(record)
                if version in versions:
                    continue
                versions.add(version)
                message_id = "rag-card:" + version
                archive = self.archives.archive(
                    thread_id=thread_id, archive_key=message_id, keep_recent=0,
                    messages=[SystemMessage(id=message_id + ":system", content="Saved knowledge records."),
                              HumanMessage(id=message_id + ":task", content="Immutable knowledge record."),
                              HumanMessage(id=message_id, content=_json(record),
                                           additional_kwargs={"rag_record": version})],
                )
                candidates.append({
                    "key": f"K{len(candidates) + 1}", "score": hit["score"],
                    "identity_hash": hit["identity_hash"], "record_hash": hit["record_hash"],
                    "snapshot_hash": version,
                    "reference": {"archive_event_id": archive.event_id, "message_id": message_id},
                })
        data = {"binding": binding, "request_event_id": started.event_id,
                "status": result.status if result is not None else "insufficient_context",
                "error_kind": result.error_kind if result is not None else None,
                "rejected_hits": result.rejected_hits if result is not None else 0,
                "http_status": result.http_status if result is not None else None, "candidates": candidates}
        _json(data).encode("utf-8")
        finished = self.events.append(thread_id=thread_id, event_type=EventType.RAG_QUERY_FINISHED,
                                      dedupe_key=key + ":finish", content=data)
        return self._batch(thread_id, finished.event_id)

    def record_selection(self, *, thread_id: str, checkpoint_event_id: str, batch_event_id: str,
                         selection_key: str, keys=None) -> RagSelection:
        checkpoint = _source_checkpoint(self.events, thread_id, checkpoint_event_id)
        state = self.events.load_content(checkpoint)["state"]
        context = _context(state)
        batch = self._batch(thread_id, batch_event_id, checkpoint.sequence)
        if (context.get("batch_event_id") != batch.event_id or _branch(state) != batch.branch_id
                or context.get("branch_id") != batch.branch_id):
            raise ValueError("RAG selection is not for the active batch")
        known = {candidate["key"] for candidate in batch.candidates}
        if "displayed_keys" in context:
            shown = context["displayed_keys"]
            if not isinstance(shown, list) or any(not isinstance(key, str) for key in shown):
                raise ValueError("invalid displayed RAG keys")
            known.intersection_update(shown)
        selected, rejected = [], 0
        for key in keys if isinstance(keys, list) else []:
            if not isinstance(key, str) or key not in known:
                rejected += 1
            elif key not in selected:
                selected.append(key)
        if keys is not None and not isinstance(keys, list):
            rejected += 1
        data = {"schema_version": 1, "checkpoint_event_id": checkpoint.event_id,
                "batch_event_id": batch.event_id, "branch_id": batch.branch_id,
                "input_digest": _digest(keys), "keys": selected, "rejected": rejected}
        event_key = "rag-selection:" + _digest(_text(selection_key))
        if self.events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=event_key) is None:
            self._require_latest(thread_id, checkpoint)
        event = self.events.append(thread_id=thread_id, event_type=EventType.RAG_SELECTION,
                                   dedupe_key=event_key, content=data)
        return RagSelection(event.event_id, tuple(selected), rejected, context)

    def load_batch(self, *, thread_id: str, batch_event_id: str) -> RagBatch:
        return self._batch(thread_id, batch_event_id)

    def read_candidate(self, *, thread_id: str, batch_event_id: str, key: str) -> dict:
        """Read one published candidate for view preparation; this does not activate it."""
        batch = self._batch(thread_id, batch_event_id)
        candidate = next((item for item in batch.candidates if item["key"] == key), None)
        if candidate is None:
            raise ValueError("unknown RAG candidate")
        event = self.events.get_event(batch_event_id)
        return self._read_card(thread_id, candidate, event.sequence - 1)

    def prepare_selected(self, *, thread_id: str, checkpoint_event_id: str,
                         selection_event_id: str, max_bytes: int = RESULT_LIMIT) -> PreparedKnowledge:
        if type(max_bytes) is not int or not 1024 <= max_bytes <= RESULT_LIMIT:
            raise ValueError("RAG preparation budget must be between 1024 and 8192 bytes")
        checkpoint = _source_checkpoint(self.events, thread_id, checkpoint_event_id)
        state = self.events.load_content(checkpoint)["state"]
        context = _context(state)
        _, selection = self._record(thread_id, selection_event_id, EventType.RAG_SELECTION, checkpoint.sequence)
        branch_id = _branch(state)
        if (context.get("selection_event_id") != selection_event_id
                or context.get("batch_event_id") != selection["batch_event_id"]
                or selection["branch_id"] != branch_id):
            raise ValueError("RAG preparation is not for the active selection")
        batch = self._batch(thread_id, selection["batch_event_id"], checkpoint.sequence)
        if batch.branch_id != branch_id:
            raise ValueError("RAG batch is from a different branch")
        seen = _provided(state, branch_id)
        binding = {"checkpoint_event_id": checkpoint.event_id, "selection_event_id": selection_event_id,
                   "branch_id": branch_id, "max_bytes": max_bytes, "provided_versions": sorted(seen)}
        key = "rag-prepared:" + selection_event_id
        cached = self.events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=key)
        if cached is not None:
            if cached.event_type != EventType.RAG_PREPARED:
                raise ValueError("invalid RAG preparation event")
            data = self.events.load_content(cached)
            if data["binding"] != binding and not (
                context.get("prepared_event_id") == cached.event_id
                and data["binding"]["selection_event_id"] == selection_event_id
                and data["binding"]["branch_id"] == branch_id and data["binding"]["max_bytes"] == max_bytes
            ):
                raise ValueError("RAG preparation identity collision")
            return PreparedKnowledge(cached.event_id, selection_event_id, branch_id,
                                     data["payload"], tuple(data["provided_versions"]))
        self._require_latest(thread_id, checkpoint)
        choices = {candidate["key"]: candidate for candidate in batch.candidates}
        payload = {"selection_event_id": selection_event_id, "items": [], "deferred": list(selection["keys"])}
        provided = []
        if _size(payload) > max_bytes:
            raise ValueError("RAG preparation envelope exceeds its budget")
        for selected in selection["keys"]:
            candidate = choices[selected]
            base = {"key": selected, "reference": candidate["reference"]}
            deferred = [value for value in payload["deferred"] if value != selected]

            def fits(item):
                return _size({**payload, "items": [*payload["items"], item], "deferred": deferred}) <= max_bytes

            if candidate["snapshot_hash"] in seen:
                item = {**base, "mode": "reference", "reason": "already_provided"}
            else:
                record = self._read_card(thread_id, candidate, checkpoint.sequence)
                item = {**base, "mode": "full", "record": record}
                if not fits(item):
                    page, anchor = render_page(self.archives, thread_id, _reference(candidate["reference"]), None)
                    item = {**base, "mode": "page", "page": page}
                    if anchor is not None and page["ok"] and not fits(item):
                        original = page["data"]["text"]
                        lo, hi = 0, len(original)
                        while lo < hi:
                            mid = (lo + hi + 1) // 2
                            page["data"]["text"] = original[:mid]
                            page["data"]["next_cursor"] = f"v3:0:{mid}"
                            if fits(item):
                                lo = mid
                            else:
                                hi = mid - 1
                        page["data"]["text"] = original[:lo]
                        page["data"]["next_cursor"] = f"v3:0:{lo}"
                    if anchor is None or not page["ok"] or not page["data"].get("text"):
                        item = {**base, "mode": "reference", "reason": "read_required"}
            if fits(item):
                payload["items"].append(item)
                payload["deferred"] = deferred
                if item["mode"] in ("full", "page"):
                    provided.append(candidate["snapshot_hash"])
        data = {"binding": binding, "payload": payload, "provided_versions": provided}
        event = self.events.append(thread_id=thread_id, event_type=EventType.RAG_PREPARED,
                                   dedupe_key=key, content=data)
        return PreparedKnowledge(event.event_id, selection_event_id, branch_id, payload, tuple(provided))
