"""RAG graph coordination and bounded candidate views, with injected query I/O."""

import json
import os
from copy import deepcopy
from dataclasses import dataclass

from langchain_core.messages import HumanMessage

from web_agent.domain.history import _reference
from web_agent.storage.events import EventType
from web_agent.rag.client import RagQueryResult
from web_agent.storage.history.knowledge_references import is_rag_reference
from web_agent.rag.store import RagKnowledgeStore
from web_agent.domain.tool_results import RESULT_LIMIT, tool_result
from web_agent.shared.json_bounds import bounded_rows, json_bytes


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class RagPolicy:
    query_limit: int = 2
    read_limit: int = 3

    def __post_init__(self):
        if any(type(value) is not int or not 0 <= value <= 100 for value in (self.query_limit, self.read_limit)):
            raise ValueError("RAG call limits must be integers between 0 and 100")

    @classmethod
    def from_environment(cls, values=None):
        values = os.environ if values is None else values
        try:
            return cls(int(values.get("WEB_AGENT_RAG_QUERY_LIMIT", "2")),
                       int(values.get("WEB_AGENT_RAG_READ_LIMIT", "3")))
        except (TypeError, ValueError):
            raise ValueError("invalid RAG call limit configuration") from None


def candidate_summary_message(message, reference):
    """Keep a recall entry, without expanding unselected candidate text."""
    if message.additional_kwargs.get("rag_kind") != "candidate":
        return None
    return message.model_copy(update={"content": _json({
        "knowledge_candidates_archived": True, "reference": reference.to_dict(),
    }), "additional_kwargs": {"rag_kind": "candidate"}})


def displayed_keys(messages, batch_id):
    keys = []
    for message in messages:
        if (message.additional_kwargs.get("rag_kind") == "candidate"
                and message.additional_kwargs.get("rag_batch_event_id") == batch_id):
            keys.extend(message.additional_kwargs.get("rag_shown_keys", []))
    return list(dict.fromkeys(keys))


def fit_candidate_messages(messages, fits):
    """Project whole Situation rows only; callers persist actual displayed keys later."""
    projected = list(messages)
    for index, message in enumerate(projected):
        if message.additional_kwargs.get("rag_kind") != "candidate":
            continue
        envelope = json.loads(message.content)
        data = envelope.get("data", envelope)
        while data.get("hits") and not fits(projected):
            removed = data["hits"].pop()
            data["unshown"].append({"key": removed["key"], "reference": removed["reference"], "reason": "budget"})
            projected[index] = message.model_copy(update={"content": _json(envelope), "additional_kwargs": {
                **message.additional_kwargs, "rag_shown_keys": [item["key"] for item in data["hits"]],
            }})
        if not fits(projected):
            projected[index] = message.model_copy(update={"content": "[知识候选已归档，当前预算不足]", "additional_kwargs": {
                **message.additional_kwargs, "rag_shown_keys": [],
            }})
    return projected


class RagRuntime:
    def __init__(self, events, client, policy):
        self.events, self.client, self.policy = events, client, policy
        self.store = RagKnowledgeStore(events)

    def quota(self, state):
        current = state.get("rag_control", {}).get("quota", {})
        if current.get("round") != state.get("tier", 0):
            current = {"round": state.get("tier", 0), "query": [], "knowledge": [], "history": [],
                       "history_base": state.get("round_progress", {}).get("history_calls", 0)}
        return deepcopy(current)

    def remaining(self, state):
        quota = self.quota(state)
        history = max(quota.get("history_base", 0) + len(quota.get("history", [])),
                      state.get("round_progress", {}).get("history_calls", 0))
        return {"query": max(0, self.policy.query_limit - len(quota.get("query", []))),
                "knowledge": max(0, self.policy.read_limit - len(quota.get("knowledge", []))),
                "history": max(0, 3 - history)}

    def kind(self, thread_id, call):
        if call["name"] == "knowledge_retrieve":
            return "query"
        if call["name"] != "read_history":
            return None
        try:
            args = call.get("args", {})
            ref = _reference({key: args.get(key) for key in ("archive_event_id", "message_id")})
            if is_rag_reference(self.events, thread_id, ref):
                return "knowledge"
        except (TypeError, ValueError):
            pass
        return "history"

    def allocation(self, state, thread_id):
        quota, remaining = self.quota(state), self.remaining(state)
        allowed = set()
        for call in state["messages"][-1].tool_calls:
            kind = self.kind(thread_id, call)
            if kind is not None and call["id"] not in quota.get(kind, []) and remaining[kind] > 0:
                allowed.add(call["id"])
                quota.setdefault(kind, []).append(call["id"])
                remaining[kind] -= 1
        return allowed, quota

    def remember_pages(self, state, thread_id, messages):
        control = deepcopy(state.get("rag_control", {}))
        branch = state.get("branch_control", {}).get("branch_id", "root")
        progress = control.get("read_pages", []) if control.get("read_branch_id") == branch else []
        for message in messages:
            try:
                if getattr(message, "name", None) == "read_history":
                    pages = [(json.loads(message.content), message.additional_kwargs.get("history_view", {}).get("cursor"),
                              message.tool_call_id)]
                elif message.additional_kwargs.get("rag_kind") == "selected":
                    pages = [(item["page"], None, message.id) for item in json.loads(message.content)["items"]
                             if item.get("mode") == "page"]
                else:
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            for payload, cursor, call_id in pages:
                try:
                    data = payload["data"]
                    reference = _reference(data["reference"])
                    if not payload["ok"] or not is_rag_reference(self.events, thread_id, reference):
                        continue
                    following = data.get("next_cursor")
                    if following is not None and not isinstance(following, str):
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                progress = [item for item in progress if item["reference"] != reference.to_dict()]
                progress.append({"reference": reference.to_dict(), "cursor": cursor,
                                 "next_cursor": following, "call_id": call_id})
        if progress:
            control.update(read_branch_id=branch, read_pages=progress)
        return control

    def continuations(self, state):
        control = state.get("rag_control", {})
        if control.get("read_branch_id") != state.get("branch_control", {}).get("branch_id", "root"):
            return []
        return bounded_rows([{"reference": item["reference"], "next_cursor": item["next_cursor"]}
                             for item in reversed(control.get("read_pages", [])) if item.get("next_cursor")][:3], 1500)

    def circuit_open(self, thread_id, round_number):
        for event in self.events.iter_events(thread_id):
            if event.event_type != EventType.RAG_QUERY_FINISHED:
                continue
            data = self.events.load_content(event)
            binding = data["binding"]
            if (binding["mode"] == "manual" and binding["round"] == round_number
                    and data["error_kind"] in ("timeout", "service_unavailable")):
                return True
        return False

    def guarded_client(self, thread_id, round_number):
        runtime = self

        class Guarded:
            settings = runtime.client.settings

            def query(self, *args, **kwargs):
                if runtime.circuit_open(thread_id, round_number):
                    return RagQueryResult("error", error_kind="circuit_open")
                return runtime.client.query(*args, **kwargs)

        return Guarded()

    def view(self, thread_id, batch, tool=False):
        data = {"batch_event_id": batch.event_id, "status": batch.status, "hits": [], "unshown": []}
        if batch.event_id is not None and batch.status not in ("ready", "empty"):
            data["error_kind"] = self.events.load_content(self.events.get_event(batch.event_id))["error_kind"]
        for candidate in batch.candidates:
            data["unshown"].append({"key": candidate["key"], "reference": candidate["reference"],
                                    "reason": "budget"})
        for candidate in batch.candidates:
            record = self.store.read_candidate(thread_id=thread_id, batch_event_id=batch.event_id, key=candidate["key"])
            row = {"key": candidate["key"], "Situation": record["Situation"], "reference": candidate["reference"]}
            next_data = deepcopy(data)
            next_data["hits"].append(row)
            next_data["unshown"] = [item for item in next_data["unshown"] if item["key"] != candidate["key"]]
            envelope = tool_result("knowledge_retrieve", next_data) if tool else next_data
            if json_bytes(envelope) <= RESULT_LIMIT:
                data = next_data
            elif json_bytes(row) > RESULT_LIMIT:
                next(item for item in data["unshown"] if item["key"] == candidate["key"])["reason"] = "situation_too_long"
        return data

    def automatic(self, state, thread_id, checkpoint_id):
        branch = state.get("branch_control", {}).get("branch_id", "root")
        scope = [branch, state.get("tier", 0)]
        control = deepcopy(state.get("rag_control", {}))
        previous = control.get("automatic", {})
        source = previous["source_checkpoint_event_id"] if previous.get("scope") == scope else checkpoint_id
        batch = self.store.query_once(thread_id=thread_id, checkpoint_event_id=source,
            request_key="automatic:" + _json(scope), client=self.guarded_client(thread_id, state.get("tier", 0) - 1))
        data = self.view(thread_id, batch)
        update = batch.as_update()
        update["rag_context"]["displayed_keys"] = [item["key"] for item in data["hits"]]
        control["automatic"] = {"scope": scope, "source_checkpoint_event_id": source}
        update["rag_control"] = control
        update["messages"] = [HumanMessage(id="rag-candidates:" + batch.request_event_id, content=_json(data),
            additional_kwargs={"rag_kind": "candidate", "rag_batch_event_id": batch.event_id,
                               "rag_shown_keys": update["rag_context"]["displayed_keys"]})] if batch.candidates else []
        return update

    def retrieve(self, thread_id, call_id, query, top_k):
        checkpoint = self.store.events.get_latest_event(thread_id, event_type=EventType.CHECKPOINT)
        source = self.events.load_content(checkpoint)["state"]
        batch = self.store.query_once(thread_id=thread_id, checkpoint_event_id=checkpoint.event_id,
            request_key="tool:" + call_id, query=query, limit=top_k,
            client=self.guarded_client(thread_id, source.get("tier", 0)))
        data = self.view(thread_id, batch, tool=True)
        return data

    def select(self, state, thread_id, checkpoint_id):
        batch_id = state.get("rag_context", {}).get("batch_event_id")
        if not batch_id:
            return {}
        reply = state["messages"][-1]
        try:
            payload = json.loads(reply.content)
        except (ValueError, TypeError):
            payload = {}
        keys = payload.get("knowledge_selection") if isinstance(payload, dict) else None
        selection = self.store.record_selection(thread_id=thread_id, checkpoint_event_id=checkpoint_id,
            batch_event_id=batch_id, selection_key="review:" + reply.id, keys=keys)
        return selection.as_update()

    def prepare(self, state, thread_id, checkpoint_id):
        context = state.get("rag_context", {})
        if (not context.get("selection_event_id") or context.get("prepared_event_id")
                or context.get("branch_id") != state.get("branch_control", {}).get("branch_id", "root")):
            return {}
        prepared = self.store.prepare_selected(thread_id=thread_id, checkpoint_event_id=checkpoint_id,
                                               selection_event_id=context["selection_event_id"])
        update = prepared.as_update(state)
        update["rag_control"] = self.remember_pages({**state, "rag_control": update["rag_control"]},
                                                    thread_id, update.get("messages", []))
        return update
