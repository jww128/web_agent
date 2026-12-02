"""Injected graph services and synthetic records only; sockets are prohibited."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from web_agent.workflow import graph as workflow
from web_agent.context.compression import _ContextCompressor
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.context.settings import ContextSettings
from web_agent.storage.events import EventType
from web_agent.runtime.execution import resume_thread
from web_agent.rag.client import RagQueryResult, RagSettings
from web_agent.rag.runtime import RagPolicy, RagRuntime, displayed_keys, fit_candidate_messages
from web_agent.runtime.rollback.runtime import replacement_update
from web_agent.tests.test_context_runtime import Summarizer, runtime
from web_agent.tests.test_rag_client import card
from web_agent.tests.test_rag_store import Client
from web_agent.domain.state import make_initial_state


CONFIG = {"configurable": {"thread_id": "t"}, "recursion_limit": 1000}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("RAG graph test must not connect")
    monkeypatch.setattr("socket.create_connection", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)
    monkeypatch.setattr("socket.getaddrinfo", unexpected)


class Model:
    model_name = "synthetic-primary"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def bind_tools(self, tools, **options):
        return Bound(self, tuple(tool.name for tool in tools))

    def bind(self, **options):
        return Bound(self, ())


class Bound:
    def __init__(self, model, names):
        self.model, self.names = model, names

    def bind(self, **options):
        return self

    def invoke(self, messages, config=None):
        self.model.calls.append((self.names, deepcopy(messages)))
        reply = self.model.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply(messages, self.names) if callable(reply) else reply


def state():
    return make_initial_state(target="sample records", goal="Review synthetic count", messages=[
        SystemMessage(id="sys", content="Review local records."),
        HumanMessage(id="task", content="Check the synthetic count."),
    ])


def bootstrap(persistence, value, entry):
    return persistence.commit(thread_id="t", node_name="fixture:initial", state_before=value, update={},
                              next_node_resolver=lambda _: entry)


def factory(persistence, model, client, *, summarizer=None, tools=(), policy=None, settings=None):
    def build(entry):
        return workflow.build_graph(persistence=persistence, entry_node=entry,
            services=SimpleNamespace(model=model, summarizer=summarizer or Summarizer(),
                                     recon_tools=list(tools), exploit_tools=[]),
            settings=settings or ContextSettings(1000000, 1000), rag_client=client,
            rag_policy=policy or RagPolicy(), registered_fact_fields={"fixture_count": ("rows",)})
    return build


@tool
def fixture_count() -> str:
    """Return a synthetic row count without side effects."""
    return json.dumps({"ok": True, "tool": "fixture_count", "data": {"rows": 12}})


def call(name, identity, args):
    return {"name": name, "id": identity, "args": args}


def test_full_graph_auto_after_snapshot_selection_and_material_only_at_analysis(tmp_path, monkeypatch):
    events, persistence, loader = runtime(tmp_path)
    original_verify = workflow.verify_node

    def verify(value):
        if value["messages"][-1].content == "FIXTURE_DONE":
            return {"success": True, "tier": value["tier"] + 1}
        return original_verify(value)

    monkeypatch.setattr(workflow, "verify_node", verify)

    def review(messages, names):
        assert names == ()
        body = next(json.loads(message.content) for message in messages
                    if message.additional_kwargs.get("rag_kind") == "candidate")
        assert [item["key"] for item in body["hits"]] == ["K1"]
        assert "FULL_KNOWLEDGE" not in str([message.content for message in messages])
        return AIMessage(content='{"review":"sample unchanged","knowledge_selection":["K1"]}')

    def next_recon(messages, names):
        assert "FULL_KNOWLEDGE" not in str([message.content for message in messages])
        return AIMessage(content="Sample ready again")

    def next_analysis(messages, names):
        assert "FULL_KNOWLEDGE" in str([message.content for message in messages])
        assert set(names) == {"read_history", "knowledge_retrieve"}
        return AIMessage(content='{"plan":"Review sample records"}')

    plan = AIMessage(content='{"plan":"Review sample records"}')
    model = Model([
        AIMessage(content="Read sample", tool_calls=[call("fixture_count", "count-1", {})]),
        AIMessage(content="Sample ready"), plan, plan, AIMessage(content="Sample checked"),
        AIMessage(content='{"progress":false,"reason":"Synthetic review","fact_ids":[]}'),
        review, next_recon, next_analysis, plan, AIMessage(content="FIXTURE_DONE"),
    ])
    client = Client(card(Action="FULL_KNOWLEDGE: verify sample records"))
    build = factory(persistence, model, client, tools=[fixture_count])
    result = build("recon").invoke(state(), CONFIG)
    assert result["success"] and len(client.calls) == 1
    stored = list(events.iter_events("t"))
    first_snapshot = next(event for event in stored if event.event_type == EventType.ROUND_SNAPSHOT)
    query_start = next(event for event in stored if event.event_type == EventType.RAG_QUERY_STARTED)
    assert first_snapshot.sequence < query_start.sequence
    assert len([event for event in stored if event.event_type == EventType.RAG_SELECTION]) == 1
    assert loader.load_latest(thread_id="t").to_state()["rag_control"]["provided_versions"]


def test_manual_query_returns_situation_then_mixed_pages_charge_independent_quotas(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    history = _HistoryArchiveStore(events).archive(thread_id="t", archive_key="fixture-history", keep_recent=0,
        messages=[SystemMessage(id="h-sys", content="saved"), HumanMessage(id="h-task", content="records"),
                  AIMessage(id="h-body", content="ORDINARY_HISTORY")])
    ordinary = {"archive_event_id": history.event_id, "message_id": "h-body"}

    def read(messages, names):
        result = json.loads(next(message.content for message in reversed(messages)
                                 if message.additional_kwargs.get("rag_kind") == "candidate"))
        assert "FULL_KNOWLEDGE" not in result["data"]["hits"][0]["Situation"]
        reference = result["data"]["hits"][0]["reference"]
        return AIMessage(content="Read both sources", tool_calls=[
            call("read_history", "knowledge-read", reference), call("read_history", "ordinary-read", ordinary)])

    def stop(messages, names):
        assert "FULL_KNOWLEDGE" in str([message.content for message in messages])
        assert "ORDINARY_HISTORY" in str([message.content for message in messages])
        raise KeyboardInterrupt()

    model = Model([AIMessage(content="Query records", tool_calls=[
        call("knowledge_retrieve", "query-1", {"query": "本地记录已读取，完整性待确认"})]), read, stop])
    client = Client(card(Action="FULL_KNOWLEDGE"))
    build = factory(persistence, model, client)
    with pytest.raises(KeyboardInterrupt):
        build("analyze").invoke(state(), CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    quota = restored["rag_control"]["quota"]
    assert quota["query"] == ["query-1"] and quota["knowledge"] == ["knowledge-read"]
    assert quota["history"] == ["ordinary-read"] and restored["round_progress"]["history_calls"] == 1
    assert restored["round_progress"]["analysis_rounds"] == 1 and len(client.calls) == 1


@pytest.mark.parametrize("timeout", [False, True])
def test_query_quota_mixed_denial_and_circuit_do_not_replay(tmp_path, timeout):
    _, persistence, loader = runtime(tmp_path)
    client = Client(result=RagQueryResult("error", error_kind="timeout")) if timeout else Client()

    def stop(messages, names):
        assert "knowledge_retrieve" not in names
        raise KeyboardInterrupt()

    requests = [call("knowledge_retrieve", f"q{index}", {"query": "sample record gap"}) for index in (1, 2, 3)]
    model = Model([AIMessage(content="Query candidates", tool_calls=requests), stop])
    with pytest.raises(KeyboardInterrupt):
        factory(persistence, model, client)("analyze").invoke(state(), CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    quota = restored["rag_control"]["quota"]
    results = [message for message in restored["messages"] if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in results] == ["q1", "q2", "q3"] and results[-1].status == "error"
    assert quota["query"] == ["q1", "q2"]
    assert len(client.calls) == (1 if timeout else 2)


def test_complete_situations_only_and_selection_rejects_unshown_key(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    client = Client(card(Situation="长状态" * 5000), card(id="sample.short", identity_hash="d" * 64))
    value = state()
    value.update(tier=1, facts={"f": {"kind": "verified", "summary": "count = 12"}},
                 round_progress={"review_pending": True})
    bootstrap(persistence, value, "rag_prepare")

    def review(messages, names):
        view = next(json.loads(message.content) for message in messages
                    if message.additional_kwargs.get("rag_kind") == "candidate")
        assert [item["key"] for item in view["hits"]] == ["K2"]
        assert view["hits"][0]["Situation"] == card()["Situation"]
        assert [item["key"] for item in view["unshown"]] == ["K1"]
        return AIMessage(content='{"knowledge_selection":["K1","K2"]}')

    model = Model([review, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=loader, graph_factory=factory(persistence, model, client))
    selected = next(event for event in events.iter_events("t") if event.event_type == EventType.RAG_SELECTION)
    data = events.load_content(selected)
    assert data["keys"] == ["K2"] and data["rejected"] == 1 and len(client.calls) == 1


@pytest.mark.parametrize("stage", ["rag_prepare", "rag_select", "rag_material"])
def test_new_node_checkpoint_interruption_recovers_without_second_query(tmp_path, monkeypatch, stage):
    events, persistence, loader = runtime(tmp_path)
    client = Client()
    value = state()
    value.update(tier=1, facts={"f": {"kind": "verified", "summary": "count = 12"}},
                 round_progress={"review_pending": True})
    bootstrap(persistence, value, "rag_prepare")
    replies = [AIMessage(content='{"knowledge_selection":["K1"]}'), AIMessage(content="sample ready"), KeyboardInterrupt()]
    model = Model(replies)
    build = factory(persistence, model, client)
    save = persistence.checkpoint_store.save

    def interrupted(**arguments):
        if arguments["checkpoint_key"].startswith("node:" + stage + ":"):
            raise OSError("synthetic RAG checkpoint interruption")
        return save(**arguments)

    monkeypatch.setattr(persistence.checkpoint_store, "save", interrupted)
    with pytest.raises(OSError, match="RAG checkpoint"):
        resume_thread(thread_id="t", loader=loader, graph_factory=build)
    monkeypatch.setattr(persistence.checkpoint_store, "save", save)
    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=loader, graph_factory=build)
    assert len(client.calls) == 1
    if stage == "rag_material":
        restored = loader.load_latest(thread_id="t").to_state()
        assert restored["rag_control"]["provided_versions"]
        assert sum(message.id.startswith("rag-material:") for message in restored["messages"]) == 1


def test_reserved_tool_quota_and_result_survive_checkpoint_interruption(tmp_path, monkeypatch):
    _, persistence, loader = runtime(tmp_path)
    client = Client()
    model = Model([AIMessage(content="Query", tool_calls=[call("knowledge_retrieve", "q1", {"query": "sample gap"})]),
                   KeyboardInterrupt()])
    build = factory(persistence, model, client)
    save = persistence.checkpoint_store.save

    def interrupted(**arguments):
        if arguments["checkpoint_key"].startswith("node:analyze_tool:"):
            raise OSError("synthetic tool checkpoint interruption")
        return save(**arguments)

    monkeypatch.setattr(persistence.checkpoint_store, "save", interrupted)
    with pytest.raises(OSError):
        build("analyze").invoke(state(), CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    assert restored["rag_control"]["quota"]["query"] == ["q1"]
    monkeypatch.setattr(persistence.checkpoint_store, "save", save)
    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=loader, graph_factory=build)
    final = loader.load_latest(thread_id="t").to_state()
    assert final["rag_control"]["quota"]["query"] == ["q1"] and len(client.calls) == 1
    assert sum(isinstance(message, ToolMessage) and message.tool_call_id == "q1" for message in final["messages"]) == 1


@pytest.mark.parametrize("emergency", [False, True])
def test_compression_projects_candidates_before_summary_without_expanding_unread_records(tmp_path, emergency):
    events, _, _ = runtime(tmp_path)
    value = state()
    value["messages"].extend([
        HumanMessage(id="candidate", content="UNSELECTED_SITUATION_SECRET", additional_kwargs={"rag_kind": "candidate"}),
        HumanMessage(id="selected", content="SELECTED_KNOWLEDGE", additional_kwargs={"rag_kind": "selected"}),
        *[AIMessage(id=f"tail-{index}", content="synthetic recent record") for index in range(12)],
    ])

    class Summary:
        def invoke(self, messages):
            serialized = str([message.content for message in messages])
            assert "UNSELECTED_SITUATION_SECRET" not in serialized
            assert "SELECTED_KNOWLEDGE" in serialized
            return AIMessage(content=json.dumps(dict(target_info="sample", attempts="done", leads="pending", knowledge="kept")))

    result = _ContextCompressor(events, Summary(), input_limit=100000).prepare(
        thread_id="t", state=value, keep_recent=0, emergency=emergency)
    assert result.status == "ready"


def test_actual_rollback_clears_knowledge_but_keeps_same_round_quota():
    value = state()
    quota = {"round": 1, "query": ["q1"], "knowledge": [], "history": []}
    value.update(branch_control={"branch_id": "old", "rollback_count": 0, "preparation": {
        "key": "synthetic", "branch_id": "old", "snapshot_event_id": "snapshot-1"}},
        rag_context={"batch_event_id": "old-batch"}, rag_control={"quota": quota, "provided_versions": ["old-version"]})
    prepared = SimpleNamespace(messages=[*value["messages"][:2], HumanMessage(id="handoff", content='{"closed_branches":[]}')])
    update = replacement_update(value, prepared)
    assert update["rag_context"] == {} and update["rag_control"] == {"quota": quota}


def test_request_projection_reduces_whole_rows_and_records_actual_display():
    message = HumanMessage(id="candidate", content=json.dumps({"batch_event_id": "b", "hits": [
        {"key": "K1", "Situation": "sample one", "reference": {}},
        {"key": "K2", "Situation": "sample two", "reference": {}},
    ], "unshown": []}), additional_kwargs={"rag_kind": "candidate", "rag_batch_event_id": "b", "rag_shown_keys": ["K1", "K2"]})
    fitted = fit_candidate_messages([message], lambda items: len(json.loads(items[0].content)["hits"]) <= 1)
    assert displayed_keys(fitted, "b") == ["K1"] and json.loads(fitted[0].content)["hits"][0]["Situation"] == "sample one"
    assert json.loads(message.content)["hits"][1]["Situation"] == "sample two"


@pytest.mark.parametrize("policy", [RagPolicy(0, 0), RagPolicy(1, 2)])
def test_policy_round_scope_preserves_limits_on_context_switch_and_resets_next_round(tmp_path, policy):
    events, _, _ = runtime(tmp_path)
    runtime_rag = RagRuntime(events, Client(), policy)
    value = state()
    value["rag_control"] = {"quota": {"round": 0, "query": ["q1"], "knowledge": ["r1"], "history": []}}
    before = runtime_rag.remaining(value)
    value["epoch"] = 1
    value["branch_control"] = {"branch_id": "another"}
    assert runtime_rag.remaining(value) == before
    value["tier"] = 1
    assert runtime_rag.remaining(value)["query"] == policy.query_limit
    assert runtime_rag.remaining(value)["knowledge"] == policy.read_limit


def test_knowledge_page_quota_does_not_consume_history_and_excess_calls_are_paired(tmp_path):
    _, persistence, loader = runtime(tmp_path)

    def read(messages, names):
        data = json.loads(next(message.content for message in reversed(messages)
                               if message.additional_kwargs.get("rag_kind") == "candidate"))["data"]
        reference = data["hits"][0]["reference"]
        return AIMessage(content="Read candidate", tool_calls=[call("read_history", f"r{index}", reference)
                                                                for index in range(4)])

    model = Model([AIMessage(content="Query", tool_calls=[call("knowledge_retrieve", "q", {"query": "sample gap"})]),
                   read, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        factory(persistence, model, Client())("analyze").invoke(state(), CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    quota = restored["rag_control"]["quota"]
    assert quota["knowledge"] == ["r0", "r1", "r2"] and quota["history"] == []
    assert restored["round_progress"]["history_calls"] == 0
    assert next(message for message in restored["messages"] if isinstance(message, ToolMessage)
                and message.tool_call_id == "r3").status == "error"


def test_invalid_query_arguments_consume_one_slot_without_query_or_echo(tmp_path):
    _, persistence, loader = runtime(tmp_path)
    client = Client()
    model = Model([AIMessage(content="Query", tool_calls=[call("knowledge_retrieve", "invalid-q",
                   {"query": "sample gap", "top_k": "PRIVATE_INVALID_5A3"})]), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        factory(persistence, model, client)("analyze").invoke(state(), CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    assert restored["rag_control"]["quota"]["query"] == ["invalid-q"] and client.calls == []
    result = next(message for message in restored["messages"] if isinstance(message, ToolMessage))
    assert "PRIVATE_INVALID_5A3" not in result.content and "invalid_argument" in result.content


def test_full_request_projection_persists_only_actually_displayed_keys(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    client = Client(card(Situation="a" * 1800), card(id="sample.second", identity_hash="d" * 64, Situation="b" * 1800))
    value = state()
    value.update(tier=1, facts={"f": {"kind": "verified", "summary": "count = 12"}},
                 round_progress={"review_pending": True})
    bootstrap(persistence, value, "rag_prepare")

    def review(messages, names):
        view = next(json.loads(message.content) for message in messages
                    if message.additional_kwargs.get("rag_kind") == "candidate")
        assert [item["key"] for item in view["hits"]] == ["K1"]
        assert len(view["hits"][0]["Situation"]) == 1800
        return AIMessage(content='{"knowledge_selection":["K1","K2"]}')

    model = Model([review, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=loader,
                      graph_factory=factory(persistence, model, client, settings=ContextSettings(4200, 1000)))
    selected = next(event for event in events.iter_events("t") if event.event_type == EventType.RAG_SELECTION)
    assert events.load_content(selected)["keys"] == ["K1"] and events.load_content(selected)["rejected"] == 1


def test_enabled_graph_actual_rollback_drops_old_knowledge_without_extra_auto_query(tmp_path, monkeypatch):
    from web_agent.tests import test_rollback_loop as existing

    build = workflow.build_graph
    original_replies = existing.primary_replies
    client = Client(card(Action="OLD_BRANCH_KNOWLEDGE_5A3"))

    def injected(**kwargs):
        kwargs["rag_client"] = client
        return build(**kwargs)

    def replies(eligible=True):
        return [AIMessage(content='{"review":"Count unchanged","knowledge_selection":["K1"]}')
                if isinstance(message, AIMessage) and message.content == '{"review":"Count unchanged"}' else message
                for message in original_replies(eligible)]

    monkeypatch.setattr(workflow, "build_graph", injected)
    monkeypatch.setattr(existing, "primary_replies", replies)
    _, _, loader, _, primary, _ = existing.start_loop(tmp_path, monkeypatch)
    restored = loader.load_latest(thread_id="t").to_state()
    assert restored["success"] and restored["branch_control"]["rollback_count"] == 1
    assert restored["rag_context"] == {} and "provided_versions" not in restored["rag_control"]
    assert len(client.calls) == 4
    new_calls = [messages for messages in primary.calls if any((message.id or "").startswith("candidate-handoff:")
                                                              for message in messages)]
    assert new_calls and all("OLD_BRANCH_KNOWLEDGE_5A3" not in str([message.content for message in messages])
                             for messages in new_calls)


@pytest.mark.parametrize("value", ["bad", "-1", "101"])
def test_invalid_policy_is_rejected_without_service_initialization(value):
    with pytest.raises(ValueError):
        RagPolicy.from_environment({"WEB_AGENT_RAG_QUERY_LIMIT": value})


@pytest.mark.parametrize("queries", [1, 2])
def test_synthetic_live_tool_replay_matches_dynamic_schema_and_is_never_persisted(tmp_path, queries):
    _, persistence, loader = runtime(tmp_path)

    def stop(messages, names):
        if queries == 1:
            assert "knowledge_retrieve" in names and any(isinstance(message, ToolMessage) for message in messages)
        else:
            assert "knowledge_retrieve" not in names and not any(isinstance(message, ToolMessage) for message in messages)
            assert all("reasoning_content" not in message.additional_kwargs for message in messages)
        raise KeyboardInterrupt()

    model = Model([AIMessage(content="Query", additional_kwargs={"reasoning_content": "SYNTHETIC_PLACEHOLDER_5A3"},
                            tool_calls=[call("knowledge_retrieve", f"q{index}", {"query": "sample gap"})
                                        for index in range(queries)]), stop])
    with pytest.raises(KeyboardInterrupt):
        factory(persistence, model, Client())("analyze").invoke(state(), CONFIG)
    assert all("reasoning_content" not in message.additional_kwargs
               for message in loader.load_latest(thread_id="t").to_state()["messages"])


def test_candidate_view_distinguishes_batch_budget_from_oversized_single_situation(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    bootstrap(persistence, state(), "fixture")
    client = Client(*[card(id=f"sample.{index}", identity_hash=str(index) * 64,
                           Situation="x" * (15000 if index == 0 else 2800)) for index in range(5)])
    rag = RagRuntime(events, client, RagPolicy())
    batch = rag.store.query_once(thread_id="t", request_key="view", query="sample gap",
                                 checkpoint_event_id=loader.load_latest(thread_id="t").checkpoint_event_id, client=client)
    view = rag.view("t", batch)
    reasons = {item["key"]: item["reason"] for item in view["unshown"]}
    assert reasons["K1"] == "situation_too_long" and "budget" in reasons.values()
    assert all(len(item["Situation"]) == 2800 for item in view["hits"])
    assert len(json.dumps(view, ensure_ascii=False).encode("utf-8")) <= 8192
