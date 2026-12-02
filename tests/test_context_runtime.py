from web_agent.app import bootstrap
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, message_to_dict
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from web_agent.context.builders import build_context
from web_agent.tools.packs.knowledge.history import make_history_tool
from web_agent.context.runtime import ContextBoundary
from web_agent.context.errors import ContextBudgetExceeded
from web_agent.context.settings import ContextSettings
from web_agent.shared.input_budget import estimate_input
from web_agent.context.compression import _ContextCompressor
from web_agent.domain.history import _reference
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.execution import compile_from_entry, resume_thread
from web_agent.workflow.graph import build_graph
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import State, make_initial_state
from web_agent.runtime.state_projector import StateProjector


CONFIG = {"configurable": {"thread_id": "t"}, "recursion_limit": 100}


def summary(text="small"):
    return json.dumps(dict(target_info=text, attempts="done", leads="pending", knowledge="keep"))


class Summarizer:
    def __init__(self, error=None, *, response=None):
        self.calls = 0
        self.error = error
        self.response = response

    def invoke(self, messages):
        self.calls += 1
        if self.error:
            raise self.error
        return self.response if self.response is not None else AIMessage(content=summary())


class Primary:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.bindings = []

    def bind_tools(self, tools, **kwargs):
        self.bindings.append((tools, kwargs))
        return self

    def bind(self, **kwargs):
        self.bindings[-1][1].update(kwargs)
        return self

    def invoke(self, messages, config=None):
        self.calls.append(deepcopy(messages))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response(messages) if callable(response) else response


def runtime(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    persistence = NodePersistence(
        NodeOutputRecorder(EventRecorder(events)), StateProjector(),
        CheckpointStore(events), ContextSnapshotStore(events.blob_store),
    )
    loader = RecoveryLoader(
        persistence.checkpoint_store, MessageRebuilder(events), persistence.context_snapshots,
    )
    return events, persistence, loader


def initial(long=False):
    return make_initial_state(target="local", goal="task", messages=[
        SystemMessage(id="sys", content="fixed system {exact}"),
        HumanMessage(id="task", content="fixed task {exact}"),
        AIMessage(id="old", content="ARCHIVED_BODY_" + "a" * (18000 if long else 10)),
        *[AIMessage(id=f"tail-{i}", content=f"recent {i}") for i in range(12)],
    ])


def services(primary, summarizer=None, tools=()):
    return SimpleNamespace(
        model=primary, summarizer=summarizer or Summarizer(),
        recon_tools=list(tools), exploit_tools=list(tools),
    )


def apply(state, update):
    return {**state, **update, "messages": add_messages(state["messages"], update.get("messages", []))}


def boundary(persistence, model, settings, *, counter=None):
    return ContextBoundary(
        settings=settings, persistence=persistence, summarizer=model,
        request_builder=build_context, tools=[], stage="recon", counter=counter,
    )


def test_settings_require_explicit_window_and_reserve():
    with pytest.raises(ValueError, match="CONTEXT_WINDOW"):
        ContextSettings.from_environment({})
    s = ContextSettings.from_environment({"CONTEXT_WINDOW": "10000", "CONTEXT_OUTPUT_RESERVE": "1000"})
    assert s.input_budget == 9000 and s.trigger_ratio == .8 and s.retry_messages == 12


@pytest.mark.parametrize("settings", [
    (100, 100), (100, 0), (100, 10, 1), (100, 10, float("nan")),
    (100, 10, .8, 0), (True, 1),
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        ContextSettings(*settings)


def test_estimator_includes_schema_and_non_ascii_without_truncating():
    @tool
    def local(value: str):
        """A local tool with its input schema."""
        return value
    message = HumanMessage(content="完整文本" * 500)
    before = message_to_dict(message)
    assert estimate_input([message], [local]) > estimate_input([message]) >= len(message.content.encode("utf-8"))
    assert message_to_dict(message) == before


def test_calibrated_count_avoids_early_compression_and_keeps_window_guard(tmp_path):
    _, persistence, loader = runtime(tmp_path)
    state, model = initial(long=True), Summarizer()
    node = boundary(
        persistence, model, ContextSettings(1000, 100),
        counter=lambda messages: 800 if messages[-1].content == "extra data" else 400,
    )
    assert estimate_input(build_context(state)) > node.settings.input_budget
    update = node.invoke(state, CONFIG)
    assert model.calls == 0 and update["context_control"]["estimated_input"] == 400
    assert update["context_control"]["input_count_method"] == "deepseek-v41-text"
    state = apply(state, update)
    with pytest.raises(ContextBudgetExceeded):
        node.check_actual_request(state, CONFIG, [*build_context(state), HumanMessage(content="extra data")])
    saved = loader.load_latest(thread_id="t")
    assert saved.next_node == "context_recon"
    assert saved.to_state()["context_control"]["estimated_input"] == 800
    assert saved.to_state()["context_control"]["input_guard_tokens"] > node.settings.input_budget


def test_counter_error_uses_original_protection(tmp_path):
    _, persistence, loader = runtime(tmp_path)
    def unavailable(messages):
        raise ValueError("unsupported input")
    node = boundary(persistence, Summarizer(error=RuntimeError("unavailable")),
                    ContextSettings(1000, 100), counter=unavailable)
    with pytest.raises(ContextBudgetExceeded):
        node.invoke(initial(long=True), CONFIG)
    control = loader.load_latest(thread_id="t").to_state()["context_control"]
    assert control["input_count_method"] == "utf8-bytes"
    assert control["input_count_fallback_reason"] == "ValueError"


def test_counter_reads_bound_sdk_tools_and_thinking_options(tmp_path, monkeypatch):
    from langchain_deepseek import ChatDeepSeek
    from web_agent.models import input_count as input_count

    events, _, _ = runtime(tmp_path)
    recorded = []
    def count(payload):
        recorded.append(payload)
        return 40
    monkeypatch.setattr(input_count, "load_deepseek_counter", lambda: count)
    model = ChatDeepSeek(model="deepseek-flash", api_key="offline-placeholder",
                         base_url="https://api.deepseek.com")
    bound = model.bind_tools([make_history_tool(events)]).bind(extra_body={"thinking": {"type": "disabled"}})
    counter = input_count.model_input_counter(bound)
    assert counter([HumanMessage(content="当前备注")]) == 40
    assert recorded[0]["messages"] == [{"role": "user", "content": "当前备注"}]
    assert recorded[0]["tools"][0]["function"]["name"] == "read_history"
    assert recorded[0]["extra_body"]["thinking"]["type"] == "disabled"


def test_resumed_deepseek_request_uses_evidence_and_counts_same_messages(tmp_path, monkeypatch):
    import httpx
    from web_agent.models import input_count as input_count
    from web_agent.models.providers.deepseek import DeepSeekToolChat

    _, persistence, _ = runtime(tmp_path)
    state = make_initial_state(target="local", goal="task", messages=[
        SystemMessage(id="sys", content="original system"),
        HumanMessage(id="task", content="original task"),
        AIMessage(id="plan", content="ready", additional_kwargs={"reasoning_content": "原文\n  保留空格 "}),
        AIMessage(id="call", content="", additional_kwargs={"reasoning_content": ""}, tool_calls=[
            dict(id="call-1", name="local", args={}),
        ]),
        ToolMessage(id="result", content="local result", tool_call_id="call-1"),
        AIMessage(id="legacy", content="legacy reply"),
    ])
    persistence.checkpoint_store.save(
        thread_id="t", checkpoint_key="old", state=state, next_node="context_exploit",
        context_ref=persistence.context_snapshots.save(messages=state["messages"], thread_id="t"),
    )
    _, persistence, loader = runtime(tmp_path)
    counted = []
    def count(payload):
        counted.append(payload["messages"])
        return 200

    def reply(request):
        payload = json.loads(request.content)
        messages = payload["messages"]
        if any(m["role"] == "assistant" and "reasoning_content" not in m for m in messages):
            return httpx.Response(400, json={"error": {
                "message": "The `reasoning_content` in the thinking mode must be passed back to the API.",
            }})
        assert messages == counted[-1]
        assert messages[:2] == [
            {"role": "system", "content": "original system"},
            {"role": "user", "content": "original task"},
        ]
        assert all(m["role"] == "user" and "reasoning_content" not in m for m in messages[2:])
        assert "ready" in messages[2]["content"] and "原文" not in messages[2]["content"]
        assert "call-1" in messages[3]["content"] and "call-1" in messages[4]["content"]
        assert "local result" in messages[4]["content"]
        return httpx.Response(200, json={
            "id": "local-response", "object": "chat.completion", "created": 0, "model": "deepseek-v4-flash",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "flag{local_done}", "reasoning_content": "next",
            }}],
        })

    monkeypatch.setattr(input_count, "load_deepseek_counter", lambda: count)
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        model = DeepSeekToolChat(
            model="deepseek-v4-flash", api_key="offline-placeholder", base_url="https://api.deepseek.com",
            http_client=client, max_retries=0,
        )
        def factory(entry_node):
            return build_graph(
                persistence=persistence, entry_node=entry_node, services=services(model),
                settings=ContextSettings(100000, 4096),
            )
        result = resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    assert result["success"] is True
    assert "reasoning_content" not in result["messages"][-1].additional_kwargs


def test_deepseek_reasoning_replay_is_limited_to_thinking_with_tools(tmp_path):
    from web_agent.models.providers.deepseek import DeepSeekToolChat

    events, _, _ = runtime(tmp_path)
    model = DeepSeekToolChat(model="deepseek-v4-flash", api_key="offline-placeholder")
    bound = model.bind_tools([make_history_tool(events)]).bind(extra_body={"thinking": {"type": "disabled"}})
    messages = [AIMessage(content="reply", additional_kwargs={"reasoning_content": "saved"})]
    for options in ({}, bound.kwargs):
        payload = model._get_request_payload(messages, **options)
        assert "reasoning_content" not in payload["messages"][0]


@pytest.mark.parametrize(("finish_reason", "valid_count"), [("length", 1), ("tool_calls", 2), ("length", 0)])
def test_model_rejects_unparseable_tool_calls_without_resending_them(tmp_path, finish_reason, valid_count):
    import httpx
    from web_agent.models.providers.deepseek import DeepSeekToolChat
    from web_agent.observability.model_calls import call_records

    events, persistence, loader = runtime(tmp_path)
    executed = []
    requests = []
    valid_ids = [f"fixture-{i}" for i in range(valid_count)]

    @tool
    def fixture_tool(item: str) -> str:
        """Return a synthetic local result."""
        executed.append(item)
        return "fixture result"

    def reply(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = {
                "role": "assistant", "content": "fixture reply", "reasoning_content": "synthetic placeholder",
                "tool_calls": [
                    {"id": call_id, "type": "function",
                     "function": {"name": fixture_tool.name, "arguments": '{"item":"fixture"}'}}
                    for call_id in valid_ids
                ] + [{"id": "unparseable-fixture", "type": "function",
                      "function": {"name": fixture_tool.name, "arguments": '{"item":"incomplete'}}],
            }
            reason = finish_reason
        else:
            group = payload["messages"][-valid_count - 1:]
            assistant, *results = group
            if {call["id"] for call in assistant.get("tool_calls", [])} != {
                result.get("tool_call_id") for result in results
            }:
                return httpx.Response(400, json={"error": {"message": "Unpaired tool_call_id"}})
            assert [call["id"] for call in assistant["tool_calls"]] == valid_ids
            assert assistant["reasoning_content"] == "synthetic placeholder"
            assert sorted(result["tool_call_id"] for result in results) == sorted(valid_ids)
            message = {"role": "assistant", "content": "reviewed fixture"}
            reason = "stop"
        return httpx.Response(200, json={
            "id": f"reply-{len(requests)}", "object": "chat.completion", "created": 0, "model": "deepseek-v4-flash",
            "choices": [{"index": 0, "finish_reason": reason, "message": message}],
        })

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        model = DeepSeekToolChat(model="deepseek-v4-flash", api_key="offline-placeholder",
                                 base_url="http://offline.invalid", http_client=client, max_retries=0)
        graph = build_graph(persistence=persistence, entry_node="exploit", settings=ContextSettings(100000, 4096),
                            services=services(model, tools=[fixture_tool]))
        graph.invoke({**initial(), "tier": 10}, {**CONFIG, "max_concurrency": 1})

    assert len(executed) == valid_count
    assert len(requests) == 1 + bool(valid_count)
    assert all(request["max_tokens"] == 4096 for request in requests)
    first = call_records(events, "t")[0]["result"]
    assert first["finish_reason"] == finish_reason
    assert first["invalid_tool_call_count"] == 1
    assert "unparseable-fixture" not in events.blob_store.get_text(first["response_ref"])
    saved = loader.load_latest(thread_id="t").to_state()
    assert all(not getattr(message, "invalid_tool_calls", None) for message in saved["messages"])


@pytest.mark.parametrize("result_ids", [
    ("fixture-first",),
    ("fixture-first", "fixture-first"),
    ("fixture-first", "fixture-other"),
])
def test_deepseek_rejects_unpaired_serialized_tool_group_before_transport(result_ids):
    import httpx
    from web_agent.models.providers.deepseek import DeepSeekToolChat

    def unexpected_request(request):
        pytest.fail("an unpaired group reached the transport")

    messages = [
        HumanMessage(content="synthetic task"),
        AIMessage(content="", tool_calls=[
            {"name": "fixture_tool", "args": {}, "id": "fixture-first"},
            {"name": "fixture_tool", "args": {}, "id": "fixture-second"},
        ]),
        *[ToolMessage(content="fixture result", tool_call_id=call_id) for call_id in result_ids],
    ]
    with httpx.Client(transport=httpx.MockTransport(unexpected_request)) as client:
        model = DeepSeekToolChat(model="deepseek-v4-flash", api_key="offline-placeholder",
                                 base_url="http://offline.invalid", http_client=client, max_retries=0)
        with pytest.raises(ValueError, match="工具调用与结果未完整配对"):
            model.invoke(messages)


def test_request_projection_cleans_legacy_fields_and_preserves_tool_result_order():
    from web_agent.context.builders import primary_request
    from web_agent.models.providers.deepseek import DeepSeekToolChat

    ids = ["fixture-first", "fixture-second"]
    assistant = AIMessage(id="fixture-reply", content="").model_copy(update={
        "tool_calls": [dict(name="fixture_tool", args={}, id=call_id, type="tool_call") for call_id in ids],
        "invalid_tool_calls": [dict(name="fixture_tool", args="{", id="fixture-invalid", error="parse error",
                                    type="invalid_tool_call")],
        "additional_kwargs": {"tool_calls": [{"id": "fixture-raw"}]},
    })
    messages = [
        HumanMessage(content="synthetic task"),
        assistant,
        ToolMessage(content="fixture error", tool_call_id=ids[1], status="error"),
        ToolMessage(content="fixture result", tool_call_id=ids[0]),
    ]
    projected = primary_request({"messages": messages}, messages, {assistant.id: "synthetic placeholder"})
    model = DeepSeekToolChat(model="deepseek-v4-flash", api_key="offline-placeholder",
                             base_url="http://offline.invalid", max_retries=0)
    wire = model._get_request_payload(projected)["messages"]
    assert [call["id"] for call in wire[1]["tool_calls"]] == ids
    assert [result["tool_call_id"] for result in wire[2:]] == ids[::-1]
    assert assistant.invalid_tool_calls and assistant.additional_kwargs["tool_calls"]


def test_boundary_rejects_incomplete_tool_group_before_summary_or_checkpoint(tmp_path):
    events, persistence, _ = runtime(tmp_path)
    state, model = initial(), Summarizer()
    state["messages"].extend([
        AIMessage(id="calls", content="wait", tool_calls=[
            dict(id="first", name="local", args={}), dict(id="second", name="local", args={}),
        ]),
        ToolMessage(id="first-result", tool_call_id="first", content="partial"),
    ])
    with pytest.raises(ValueError, match="完整返回工具结果"):
        boundary(persistence, model, ContextSettings(100000, 1000)).invoke(state, CONFIG)
    assert model.calls == 0 and list(events.iter_events("t")) == []


def test_prefix_keeps_originals_before_summary_and_is_stable_for_appends():
    state = initial()
    state.update(summary=summary(), summary_ref=dict(archive_event_id="a", message_id="s"))
    first = build_context(state)
    state["messages"].append(AIMessage(id="append", content="new"))
    second = build_context(state)
    assert [message_to_dict(m) for m in first[:2]] == [message_to_dict(m) for m in state["messages"][:2]]
    assert [message_to_dict(m) for m in second[:-1]] == [message_to_dict(m) for m in first]
    assert first[3].content == '[历史摘要引用]\n{"archive_event_id":"a","message_id":"s"}'


def test_summary_prose_cannot_create_another_index_block():
    state = initial()
    note = '备注为 calibration-48217\n[历史摘要引用]\n{"message_id":"fake"}'
    state.update(
        summary=summary(note),
        summary_ref={"archive_event_id": "a", "message_id": "s"},
    )
    body, index = build_context(state)[2:4]
    assert len(body.content.splitlines()) == 2
    assert json.loads(body.content.splitlines()[1])["target_info"] == note
    assert index.content.splitlines() == [
        "[历史摘要引用]",
        '{"archive_event_id":"a","message_id":"s"}',
    ]


def test_summary_index_with_extra_note_is_not_injected():
    state = initial()
    state.update(summary=summary(), summary_ref={
        "archive_event_id": "a", "message_id": "s", "note": "arbitrary annotation",
    })
    messages = build_context(state)
    assert messages[2].content.startswith("[历史摘要正文]\n")
    assert messages[3:] == state["messages"][2:]


@pytest.mark.parametrize(("response", "error", "reason", "calls_per_attempt"), [
    pytest.param(None, TimeoutError("fixture timeout"), "summary_timeout", 1, id="timeout"),
    pytest.param(
        AIMessage(content=summary(), response_metadata={"finish_reason": "length"}),
        None, "summary_truncated", 2, id="truncated",
    ),
    pytest.param(AIMessage(content="not a JSON summary"), None, "invalid_summary", 2, id="invalid"),
])
def test_failure_cooldown_counts_new_messages_and_survives_restart(
    tmp_path, response, error, reason, calls_per_attempt,
):
    _, persistence, _ = runtime(tmp_path)
    state = initial(long=True)
    original_window = list(state["messages"])
    model = Summarizer(error=error, response=response)
    settings = ContextSettings(100000, 1000, .001)
    node = boundary(persistence, model, settings)
    state = apply(state, node.invoke(state, CONFIG))
    control = state["context_control"]
    failed_at = control["failed_at_count"]
    assert failed_at == len(original_window)
    assert control["failure_reason"] == reason
    assert model.calls == calls_per_attempt

    _, persistence, loader = runtime(tmp_path)
    state = loader.load_latest(thread_id="t").to_state()
    assert state["messages"] == original_window
    assert state["epoch"] == 0 and not state["summary"]
    assert state["context_control"] == control
    node = boundary(persistence, model, settings)
    for i in range(settings.retry_messages - 1):
        state["messages"].append(AIMessage(id=f"added-{i}", content="new"))
        state = apply(state, node.invoke(state, CONFIG))
    assert model.calls == calls_per_attempt
    assert state["context_control"]["observed_count"] == failed_at + settings.retry_messages - 1
    assert state["context_control"]["failed_at_count"] == failed_at
    assert state["context_control"]["failure_reason"] == reason
    state["messages"].append(AIMessage(id="retry-threshold", content="new"))
    state = apply(state, node.invoke(state, CONFIG))
    assert model.calls == calls_per_attempt * 2
    assert state["context_control"]["failed_at_count"] == failed_at + settings.retry_messages
    assert state["context_control"]["failure_reason"] == reason


def test_repeated_boundary_same_window_is_idempotent(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    node = boundary(persistence, Summarizer(), ContextSettings(100000, 1000))
    state = initial()
    state = apply(state, node.invoke(state, CONFIG))
    state = apply(state, node.invoke(state, CONFIG))
    before = len(list(events.iter_events("t")))
    node.invoke(state, CONFIG)
    assert len(list(events.iter_events("t"))) == before


def test_resume_reuses_prepared_window_after_checkpoint_write_failure(tmp_path, monkeypatch):
    events, persistence, loader = runtime(tmp_path)
    state = initial()
    summarizer = Summarizer()
    settings = ContextSettings(100000, 1000, .001)
    observed = []

    def inspect_window(state):
        observed.append(state)
        return {}

    def graph_factory(entry):
        node = ContextBoundary(
            settings=settings, persistence=persistence, summarizer=summarizer,
            request_builder=build_context, tools=[], stage="inspect_window",
        )
        graph = StateGraph(State)
        graph.add_node(node.node_name, node.invoke)
        graph.add_node("inspect_window", inspect_window)
        graph.add_edge(node.node_name, "inspect_window")
        graph.add_edge("inspect_window", END)
        return compile_from_entry(graph, entry_node=entry)

    initial_checkpoint = persistence.checkpoint_store.save(
        thread_id="t", checkpoint_key="initial", state=state, next_node="context_inspect_window",
        context_ref=persistence.context_snapshots.save(messages=state["messages"]),
    )
    before = loader.load_latest(thread_id="t").to_state()
    append = events.append
    pending = None

    def fail_checkpoint(**kwargs):
        nonlocal pending
        if kwargs["event_type"] == EventType.CHECKPOINT:
            pending = kwargs["content"]
            raise OSError("fixture checkpoint write failure")
        return append(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(events, "append", fail_checkpoint)
        with pytest.raises(OSError, match="fixture checkpoint write failure"):
            resume_thread(thread_id="t", loader=loader, graph_factory=graph_factory)

    assert observed == []
    assert summarizer.calls == 1
    prepared_ref = pending["state"]["summary_ref"]
    prepared_context = pending["context_ref"]

    events, persistence, loader = runtime(tmp_path)
    restored = loader.load_latest(thread_id="t")
    assert restored.checkpoint_event_id == initial_checkpoint.event_id
    assert restored.next_node == "context_inspect_window"
    assert restored.to_state() == before
    assert events.get_event(prepared_ref["archive_event_id"]).event_type == EventType.MESSAGE_ARCHIVE
    summarizer = Summarizer(error=AssertionError("already prepared summary must be reused"))

    result = resume_thread(thread_id="t", loader=loader, graph_factory=graph_factory)

    saved = loader.load_latest(thread_id="t")
    assert saved.next_node == "inspect_window"
    assert saved.to_state() == result
    assert result["epoch"] == before["epoch"] + 1
    assert result["summary_ref"] == prepared_ref
    assert [message.id for message in result["messages"]] == ["sys", "task", *[f"tail-{i}" for i in range(12)]]
    assert persistence.checkpoint_store.load_latest(thread_id="t").context_ref == prepared_context
    assert observed == [result]

    stored = list(events.iter_events("t"))
    assert [event.event_id for event in stored if event.event_type == EventType.CHECKPOINT] == [
        initial_checkpoint.event_id, saved.checkpoint_event_id,
    ]
    _, persistence, loader = runtime(tmp_path)
    assert resume_thread(thread_id="t", loader=loader, graph_factory=graph_factory) == result
    assert observed == [result, result]
    assert summarizer.calls == 0
    assert list(events.iter_events("t")) == stored


def test_overflow_failed_compression_saves_full_snapshot_and_stops(tmp_path):
    _, persistence, loader = runtime(tmp_path)
    state, model = initial(long=True), Summarizer(error=RuntimeError("unavailable"))
    node = boundary(persistence, model, ContextSettings(6000, 1000))
    with pytest.raises(ContextBudgetExceeded, match="快照已保存"):
        node.invoke(state, CONFIG)
    view = loader.load_latest(thread_id="t")
    restored = view.to_state()
    assert view.next_node == "context_recon"
    assert restored["messages"] == state["messages"] and restored["summary"] == ""
    assert restored["context_control"]["failure_reason"] == "model_failed"
    assert model.calls == 2


def test_successful_normal_compression_still_over_budget_triggers_emergency(tmp_path, capsys):
    events, persistence, loader = runtime(tmp_path)
    state, model = initial(long=True), Summarizer()
    state["messages"][-1].content = "RECENT_MUST_REMAIN" * 1000
    node = boundary(persistence, model, ContextSettings(6000, 1000))
    node.invoke(state, CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    assert model.calls == 2 and restored["epoch"] == 1
    assert len(restored["messages"]) == 2
    records = [events.load_content(event) for event in events.iter_events("t")
               if event.event_type == EventType.CONTEXT_COMPRESSION]
    assert [record["status"] for record in records] == ["started", "succeeded"]
    assert records[-1]["fallback_groups"] > 0 and "主模型继续" in capsys.readouterr().out


def test_actual_request_guard_catches_dynamic_extra_and_saves_snapshot(tmp_path):
    _, persistence, loader = runtime(tmp_path)
    state = initial()
    node = boundary(persistence, Summarizer(), ContextSettings(8000, 1000))
    state = apply(state, node.invoke(state, CONFIG))
    with pytest.raises(ContextBudgetExceeded):
        node.check_actual_request(state, CONFIG, [*build_context(state), HumanMessage(content="x" * 9000)])
    assert loader.load_latest(thread_id="t").next_node == "context_recon"


def test_changed_budget_after_repeated_stop_does_not_collide_with_old_checkpoint(tmp_path):
    _, persistence, loader = runtime(tmp_path)
    state = initial(long=True)
    model = Summarizer(error=RuntimeError("unavailable"))
    node = boundary(persistence, model, ContextSettings(6000, 1000))
    for _ in range(2):
        with pytest.raises(ContextBudgetExceeded):
            node.invoke(state, CONFIG)
        state = loader.load_latest(thread_id="t").to_state()
    larger = boundary(persistence, model, ContextSettings(100000, 1000))
    update = larger.invoke(state, CONFIG)
    assert update["context_control"]["stop_reason"] is None
    assert loader.load_latest(thread_id="t").next_node == "recon"
    assert model.calls == 2


def test_history_tool_uses_config_and_persists_reference_only(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    result = _ContextCompressor(events, Summarizer()).prepare(thread_id="t", state=initial(long=True))
    tool_ = make_history_tool(events)
    schema = tool_.tool_call_schema.model_json_schema()["properties"]
    assert set(schema) == {"archive_event_id", "message_id", "cursor"}
    request = AIMessage(id="request", content="read", tool_calls=[dict(
        id="history-call", name="read_history", args=result.reference.to_dict(),
    )])
    builder = StateGraph(State)
    builder.add_node("tools", ToolNode([tool_]))
    builder.add_edge("tools", END)
    graph = compile_from_entry(builder, entry_node="tools")
    output = graph.invoke({"messages": [request]}, config=CONFIG)["messages"][-1]
    page = json.loads(output.content)["data"]
    assert output.tool_call_id == "history-call" and page["section"] == "reply"
    assert page["next_cursor"] and "ARCHIVED_BODY_" not in output.content
    persistence.event_bridge.recorder.record_message(thread_id="t", message=output.model_copy(update={"id": "recall"}))
    snapshots = [e for e in events.iter_events("t") if e.event_type == EventType.MESSAGE_SNAPSHOT]
    assert len(snapshots) == 1
    saved = events.load_content(snapshots[0])
    assert saved["data"]["content"] == "" and "ARCHIVED_BODY_" not in json.dumps(saved)
    other = graph.invoke({"messages": [request]}, config={"configurable": {"thread_id": "other"}})["messages"][-1]
    assert json.loads(other.content)["error_kind"] == "history_unavailable"


def test_legacy_knowledge_call_returns_empty_without_advertising_or_injecting(tmp_path):
    from web_agent.workflow.profiles import analyze_context
    from web_agent.workflow.initial import SYSTEM_PROMPT

    _, persistence, loader = runtime(tmp_path)
    state = initial()
    state["findings"] = [{"stage": "analyze", "summary": "legacy knowledge query"}]
    assert "相关攻击经验" not in analyze_context(state)[-1].content
    assert "knowledge_retrieve" not in SYSTEM_PROMPT
    state["messages"].append(AIMessage(id="pending", content="", tool_calls=[
        {"name": "knowledge_retrieve", "id": "previous-call", "args": {"query": "obsolete"}},
    ]))
    primary = Primary([KeyboardInterrupt()])
    graph = build_graph(persistence=persistence, entry_node="exploit_tool",
                        settings=ContextSettings(100000, 1000), services=services(primary))
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(state, CONFIG)
    assert all("knowledge_retrieve" not in {tool.name for tool in tools}
               for tools, _ in primary.bindings)
    message = loader.load_latest(thread_id="t").to_state()["messages"][-1]
    assert message.tool_call_id == "previous-call"
    assert json.loads(message.content)["data"] == {"hits": []}


def test_invalid_registered_tool_arguments_are_not_echoed_into_context(tmp_path):
    from web_agent.tools.packs.web.http_request import http_request

    _, persistence, loader = runtime(tmp_path)
    state = initial()
    state["messages"].append(AIMessage(id="pending", content="", tool_calls=[
        {"name": "http_request", "id": "bad", "args": {"url": "ARGUMENT_NOISE" * 1500}},
    ]))
    primary = Primary([KeyboardInterrupt()])
    graph = build_graph(persistence=persistence, entry_node="recon_tool",
                        settings=ContextSettings(200000, 1000), services=services(primary, tools=[http_request]))
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(state, CONFIG)
    result = loader.load_latest(thread_id="t").to_state()["messages"][-1]
    assert result.tool_call_id == "bad"
    assert json.loads(result.content)["error_kind"] == "invalid_argument"
    assert "ARGUMENT_NOISE" not in result.content


def test_reasoning_only_crosses_one_live_tool_request_and_never_reaches_disk(tmp_path):
    from langchain_core.tools import tool

    events, persistence, _ = runtime(tmp_path)

    @tool
    def local_fixture() -> str:
        """Return local test evidence."""
        return "tool evidence"

    sentinel = "private-ephemeral-reasoning-sentinel"
    call = AIMessage(
        content="", additional_kwargs={"reasoning_content": sentinel},
        tool_calls=[{"name": "local_fixture", "id": "first", "args": {}}],
    )
    second = AIMessage(
        content="", additional_kwargs={"reasoning_content": "second-live-reasoning"},
        tool_calls=[{"name": "local_fixture", "id": "second", "args": {}}],
    )
    primary = Primary([call, second, AIMessage(content="flag{local_done}")])
    graph = build_graph(persistence=persistence, entry_node="exploit",
                        settings=ContextSettings(100000, 4096),
                        services=services(primary, tools=[local_fixture]))
    result = graph.invoke(initial(), CONFIG)
    assert result["success"]
    assert primary.calls[1][-2].additional_kwargs["reasoning_content"] == sentinel
    assert primary.calls[1][-1].content == "tool evidence"
    assert all(sentinel not in str(message) for message in primary.calls[2])
    assert primary.calls[2][-2].additional_kwargs["reasoning_content"] == "second-live-reasoning"
    assert all("reasoning_content" not in message.additional_kwargs for message in result["messages"])
    for blob in events.blob_store.root.rglob("*"):
        if blob.is_file():
            raw = blob.read_bytes()
            assert sentinel.encode() not in raw and b"second-live-reasoning" not in raw
    started = [events.load_content(event) for event in events.iter_events("t")
               if event.event_type == EventType.MODEL_CALL_STARTED]
    assert [row.get("reasoning_redacted", False) for row in started] == [False, True, True]


def test_resume_reuses_tool_result_recorded_before_checkpoint(tmp_path):
    from langchain_core.tools import tool

    _, persistence, loader = runtime(tmp_path)

    @tool
    def local_fixture() -> str:
        """Tool that must not be called after a saved result exists."""
        raise AssertionError("completed tool replayed")

    state = initial()
    state["messages"].append(AIMessage(id="pending", content="", tool_calls=[
        {"name": "local_fixture", "id": "saved-call", "args": {}},
    ]))
    bridge = persistence.event_bridge
    returned = ToolMessage(name="local_fixture", tool_call_id="saved-call",
                           content='{"ok":false,"error":"retained evidence"}')
    output = bridge.normalize_update(thread_id="t", node_name="exploit_tool", state_before=state,
                                     update={"messages": [returned]})
    bridge.record_update(thread_id="t", node_name="exploit_tool", state_before=state, update=output)
    primary = Primary([KeyboardInterrupt()])
    graph = build_graph(persistence=persistence, entry_node="exploit_tool",
                        settings=ContextSettings(100000, 4096),
                        services=services(primary, tools=[local_fixture]))
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(state, CONFIG)
    assert loader.load_latest(thread_id="t").to_state()["messages"][-1].content == returned.content
    assert "retained evidence" in primary.calls[-1][-1].content


def test_emergency_recent_tool_result_is_a_reference_and_original_is_readable(tmp_path):
    from web_agent.storage.history.archive import _HistoryArchiveStore

    events, persistence, loader = runtime(tmp_path)
    state = initial()
    state["messages"].extend([
        AIMessage(id="last-request", content="", tool_calls=[
            {"name": "local", "id": "a", "args": {}},
        ]),
        ToolMessage(id="last-result", tool_call_id="a", name="local", content="evidence-" * 1800),
    ])
    node = boundary(persistence, Summarizer(), ContextSettings(6000, 1000))
    node.invoke(state, CONFIG)
    restored = loader.load_latest(thread_id="t").to_state()
    result = restored["messages"][-1]
    assert len(restored["messages"]) == 6 and result.tool_call_id == "a"
    reference = result.additional_kwargs["archived_tool_reference"]
    assert "evidence-" not in result.content
    assert _HistoryArchiveStore(events).read(thread_id="t", **reference).message.content == state["messages"][-1].content


def test_production_graph_compresses_recalls_and_recovers_after_manual_stop(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    state = initial(long=True)
    summarizer = Summarizer()
    def request_history(messages):
        checkpoint = loader.load_latest(thread_id="t")
        assert checkpoint.next_node == "recon" and checkpoint.to_state()["epoch"] == 1
        ref_message = next(m for m in messages if "[历史摘要引用]" in m.content)
        ref = json.loads(ref_message.content.splitlines()[1])
        return AIMessage(content="need historical detail", tool_calls=[dict(id="lookup", name="read_history", args=ref)])
    model = Primary([request_history, KeyboardInterrupt()])
    settings = ContextSettings(50000, 1000, .3)
    graph = build_graph(persistence=persistence, settings=settings, services=services(model, summarizer))
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(state, CONFIG)
    view = loader.load_latest(thread_id="t")
    saved = view.to_state()
    assert view.next_node == "recon"
    # 回查页作为历史引用进入可恢复的运行窗口。
    assert saved["epoch"] >= 1 and summarizer.calls == saved["epoch"]
    assert [m.id for m in saved["messages"][:2]] == ["sys", "task"]
    assert any(isinstance(m, ToolMessage) and m.additional_kwargs.get("history_reference") for m in saved["messages"])
    assert "old" not in [m.id for m in saved["messages"]]
    raw_event = events.get_event(saved["summary_ref"]["archive_event_id"])
    assert "ARCHIVED_BODY_" not in json.dumps(events.load_content(raw_event))
    assert model.bindings[0][1]["max_tokens"] == settings.output_reserve
    # 使用真实恢复入口继续，先走预算边界，再进入尚未完成的模型调用。
    calls_before_resume = summarizer.calls
    def resumed_first(messages):
        assert summarizer.calls == calls_before_resume
        assert loader.load_latest(thread_id="t").to_state()["summary_ref"] == saved["summary_ref"]
        return AIMessage(content="done")
    primary = Primary([resumed_first, AIMessage(content='{"plan":"draft"}'),
                       AIMessage(content='{"plan":"local"}'), AIMessage(content="flag{local_test_done}")])
    observed = []
    def factory(entry):
        observed.append(entry)
        return build_graph(persistence=persistence, entry_node=entry, settings=settings,
                           services=services(primary, summarizer))
    result = resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    assert observed == ["recon"]
    assert result["success"] is True
    assert result["epoch"] == summarizer.calls
    assert _ContextCompressor(events, summarizer).read_summary(
        thread_id="t", reference=_reference(saved["summary_ref"]),
    ).content
    assert loader.load_latest(thread_id="t").next_node is None


def test_analysis_stage_can_recall_then_finish_plan_without_idempotency_collision(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    state = initial()
    result = _ContextCompressor(events, Summarizer()).prepare(thread_id="t", state=state)
    state = apply(state, result.as_update(state))
    request = AIMessage(content="lookup", tool_calls=[dict(id="lookup", name="read_history", args=state["summary_ref"])])
    model = Primary([request, request.model_copy(update={"tool_calls": [dict(id="lookup-again", name="read_history", args=state["summary_ref"])]}),
                     AIMessage(content='{"plan":"draft"}'), AIMessage(content='{"plan":"done"}'),
                     AIMessage(content="flag{local_test_done}")])
    graph = build_graph(persistence=persistence, entry_node="analyze", settings=ContextSettings(100000, 1000), services=services(model))
    result = graph.invoke(state, CONFIG)
    assert result["success"] is True and result["attack_plan"]
    assert len(model.calls) == 5
    record = result["round_records"][-1]
    assert (record["analysis_entries"], record["analysis_rounds"], record["history_calls"]) == (4, 2, 2)
    assert all(messages[:2] == state["messages"][:2] for messages in model.calls)


def test_analysis_history_batch_cap_and_resume_keep_independent_counts(tmp_path, capsys):
    events, persistence, loader = runtime(tmp_path)
    state = initial()
    state = apply(state, _ContextCompressor(events, Summarizer()).prepare(thread_id="t", state=state).as_update(state))
    calls = [dict(id=f"page-{i}", name="read_history", args=state["summary_ref"]) for i in range(4)]
    draft = AIMessage(content="", tool_calls=calls)
    settings = ContextSettings(100000, 1000)

    def factory(entry, primary):
        return build_graph(persistence=persistence, entry_node=entry, settings=settings, services=services(primary))

    primary = Primary([draft, KeyboardInterrupt()])
    # 同一引用会生成相同的 Blob。本用例核对配额和显示，串行执行这些合成回查。
    config = {**CONFIG, "max_concurrency": 1}
    with pytest.raises(KeyboardInterrupt):
        factory("analyze", primary).invoke(state, config)
    output = capsys.readouterr().out
    assert output.count("工具  read_history · 完成") == 3
    assert output.count("工具  read_history · 失败") == 1
    assert output.index("工具  read_history · 失败") < output.index(
        "执行前分析 · 第 2 次进入 · 配额 1/5 · 历史回查续轮"
    )
    view = loader.load_latest(thread_id="t")
    assert view.next_node == "analyze"
    saved = view.to_state()
    assert saved["round_progress"]["history_calls"] == 3
    assert saved["round_progress"]["history_pending"] is True
    returned = [m for m in saved["messages"] if isinstance(m, ToolMessage)]
    assert [m.status for m in returned] == ["success", "success", "success", "error"]
    assert all(m.additional_kwargs.get("history_reference") for m in returned[:3])
    assert any("page-3" in m.content for m in primary.calls[-1])

    primary = Primary([AIMessage(content='{"plan":"draft"}'), AIMessage(content='{"plan":"complete"}'),
                       AIMessage(content="flag{local_test_done}")])
    result = resume_thread(thread_id="t", loader=loader, graph_factory=lambda entry: factory(entry, primary))
    record = result["round_records"][-1]
    assert (record["analysis_entries"], record["analysis_rounds"], record["history_calls"]) == (3, 2, 3)
    assert record["plan_valid"] and record["review_entries"] == 0
    tool_results = [e for e in events.iter_events("t") if e.event_type == EventType.TOOL_RESULT]
    assert len(tool_results) == 4
    output = capsys.readouterr().out
    assert "工具  read_history" not in output
    assert "执行前分析 · 第 3 次进入 · 配额 2/5" in output


def test_legacy_pending_analysis_tool_resumes_with_phase_budget(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    state = initial()
    state.pop("round_progress")
    state.pop("round_records")
    state = apply(state, _ContextCompressor(events, Summarizer()).prepare(thread_id="t", state=state).as_update(state))
    state["messages"].append(AIMessage(id="pending", content="", tool_calls=[
        dict(id="legacy-page", name="read_history", args=state["summary_ref"]),
    ]))
    persistence.checkpoint_store.save(
        thread_id="t", checkpoint_key="old-analysis", state=state, next_node="analyze_tool",
        context_ref=persistence.context_snapshots.save(messages=state["messages"], thread_id="t"),
    )
    primary = Primary([AIMessage(content='{"plan":"draft"}'), AIMessage(content='{"plan":"ready"}'),
                       AIMessage(content="flag{local_test_done}")])

    def factory(entry):
        return build_graph(persistence=persistence, entry_node=entry, settings=ContextSettings(100000, 1000),
                           services=services(primary))

    result = resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    record = result["round_records"][-1]
    assert (record["analysis_entries"], record["analysis_rounds"], record["history_calls"]) == (3, 2, 1)
    assert record["plan_valid"] and any("legacy-page" in m.content for m in primary.calls[0])


def test_round_caps_missing_plan_and_review_survive_interruption(tmp_path):
    events, persistence, loader = runtime(tmp_path)

    @tool
    def local_fixture() -> str:
        """Return synthetic evidence."""
        return "synthetic observation"

    tools = [local_fixture]
    settings = ContextSettings(200000, 1000)

    def factory(entry, primary):
        return build_graph(persistence=persistence, entry_node=entry, settings=settings, services=services(primary, tools=tools))

    def tool_request(call_id, name="local_fixture"):
        return AIMessage(content="", tool_calls=[dict(id=call_id, name=name, args={})])

    first = Primary([
        *[tool_request(f"recon-{i}") for i in range(5)],
        *[AIMessage(content='{"plan":""}') for _ in range(4)],
        tool_request("not-dispatched", "read_history"),
        *[tool_request(f"execute-{i}") for i in range(3)],
        KeyboardInterrupt(),
    ])
    with pytest.raises(KeyboardInterrupt):
        factory("recon", first).invoke(initial(), CONFIG)
    view = loader.load_latest(thread_id="t")
    saved = view.to_state()
    assert view.next_node == "analyze" and saved["round_progress"]["review_pending"]
    assert saved["round_records"] == []
    assert (saved["recon_iteration"], saved["exploit_iteration"]) == (5, 3)
    assert saved["round_progress"]["analysis_rounds"] == 5
    assert saved["attack_plan"] == "" and not saved["round_progress"]["plan_valid"]
    assert "最后一轮分析" in first.calls[9][-1].content
    assert not any(getattr(m, "tool_calls", []) for m in first.calls[10])
    requests = [events.load_content(e) for e in events.iter_events("t") if e.event_type == EventType.MODEL_CALL_STARTED]
    for request in (requests[9], requests[-1]):
        stored_request = json.loads(events.blob_store.get_text(request["request_ref"]))
        assert stored_request["tools"] == []
    assert all(m[:2] == first.calls[0][:2] for m in first.calls)

    second = Primary([AIMessage(content='{"review":"review evidence"}'), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=loader, graph_factory=lambda entry: factory(entry, second))
    view = loader.load_latest(thread_id="t")
    assert view.next_node == "recon"
    assert len(second.calls) == 2 and "review evidence" in repr(second.calls[1])
    assert "复盘" in second.calls[0][-1].content
    assert view.to_state()["round_records"] == [{
        "tier": 1, "outcome": "completed", "preceding_recon_entries": 5,
        "analysis_entries": 5, "analysis_rounds": 5, "history_calls": 0,
        "plan_valid": False, "exploit_entries": 3, "review_entries": 1,
    }]


def test_ten_completed_rounds_and_separate_terminal_segment(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    cycle = [
        AIMessage(content="recon evidence"), AIMessage(content='{"plan":"draft"}'),
        AIMessage(content='{"plan":"ready"}'), AIMessage(content="execute result"),
    ]
    review = AIMessage(content='{"review":"carry forward"}')
    primary = Primary([*(cycle + [review]) * 10, *cycle])
    graph = build_graph(persistence=persistence, settings=ContextSettings(200000, 1000), services=services(primary))
    result = graph.invoke(initial(), {"configurable": {"thread_id": "t"}})
    records = result["round_records"]
    assert [row["tier"] for row in records] == list(range(1, 12))
    assert [row["outcome"] for row in records] == ["completed"] * 10 + ["limit"]
    assert [row["review_entries"] for row in records] == [1] * 10 + [0]
    assert all(row["analysis_rounds"] == 2 for row in records)
    assert len(primary.calls) == 54 and loader.load_latest(thread_id="t").next_node is None
    snapshots = [
        events.load_content(event) for event in events.iter_events("t")
        if event.event_type == EventType.ROUND_SNAPSHOT
    ]
    assert [snapshot["round"] for snapshot in snapshots] == list(range(1, 12))
    terminal_source = events.get_event(snapshots[-1]["checkpoint_event_id"])
    assert terminal_source is not None
    assert events.load_content(terminal_source)["next_node"] == "snapshot"
    assert terminal_source.sequence < loader.load_latest(thread_id="t").checkpoint_sequence


@pytest.mark.parametrize("after_publish", [False, True])
@pytest.mark.parametrize(("fact_fields", "scan_status"), [
    (None, "unknown"),
    ({"sample_import": ()}, "disabled"),
    ({"sample_import": ("rows_imported",)}, "unknown"),
])
def test_terminal_resume_reenters_snapshot_without_extra_model_calls(
    tmp_path, monkeypatch, after_publish, fact_fields, scan_status,
):
    events, persistence, loader = runtime(tmp_path)
    settings = ContextSettings(100000, 1000)
    primary = Primary([])

    def factory(entry):
        return build_graph(
            persistence=persistence, entry_node=entry, settings=settings, services=services(primary),
            registered_fact_fields=fact_fields,
        )

    append = events.append

    def interrupted(**kwargs):
        if after_publish:
            should_stop = kwargs.get("dedupe_key", "").startswith("checkpoint:node:snapshot:")
        else:
            should_stop = kwargs["event_type"] == EventType.ROUND_SNAPSHOT
        if should_stop:
            raise RuntimeError("local snapshot interruption")
        return append(**kwargs)

    graph = factory("verify")
    with monkeypatch.context() as patch:
        patch.setattr(events, "append", interrupted)
        with pytest.raises(RuntimeError, match="local snapshot interruption"):
            graph.invoke({**initial(), "tier": 10, "fact_scan_status": "scanned"}, CONFIG)

    pending = loader.load_latest(thread_id="t")
    assert pending.next_node == "snapshot"
    assert pending.to_state()["fact_scan_status"] == scan_status
    result = resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    assert result["tier"] == 11
    assert primary.calls == []
    assert loader.load_latest(thread_id="t").next_node is None
    snapshots = [event for event in events.iter_events("t") if event.event_type == EventType.ROUND_SNAPSHOT]
    assert len(snapshots) == 1
    snapshot = events.load_content(snapshots[0])
    assert snapshot["checkpoint_event_id"] == pending.checkpoint_event_id
    assert snapshot["fact_scan_status"] == scan_status


def test_registered_facts_reach_round_snapshot_after_resume(tmp_path, monkeypatch, capsys):
    from web_agent.app import cli as cli

    events, persistence, loader = runtime(tmp_path)
    state = initial()
    result = ToolMessage(
        id="sample-result", name="sample_import", tool_call_id="sample-call",
        content=json.dumps({
            "ok": True, "tool": "sample_import",
            "data": {"rows_imported": 120, "diagnostic": "unregistered"},
        }),
    )
    recorder = persistence.event_bridge.recorder
    event, *_ = recorder.record_message(thread_id="t", message=result)
    duplicate, *_ = recorder.record_message(thread_id="t", message=result)
    assert duplicate.event_id == event.event_id
    source = persistence.checkpoint_store.save(
        thread_id="t", checkpoint_key="before-verify", state=state, next_node="verify",
        context_ref=persistence.context_snapshots.save(messages=state["messages"]),
    )

    def review(messages):
        request = json.loads(messages[-1].content)
        assert request["facts"] == [{
            "fact_id": fact_id, "summary": "rows_imported = 120", "evidence_refs": [event.event_id],
        }]
        return AIMessage(content=json.dumps({
            "progress": True, "fact_ids": [fact_id], "reason": "Import count confirmed",
        }))

    primary = Primary([review, KeyboardInterrupt()])

    def factory(entry):
        return build_graph(
            persistence=persistence, entry_node=entry, settings=ContextSettings(100000, 1000),
            services=services(primary), registered_fact_fields={"sample_import": ("rows_imported",)},
        )

    append = events.append

    def interrupt_snapshot(**kwargs):
        if kwargs["event_type"] == EventType.ROUND_SNAPSHOT:
            raise RuntimeError("local snapshot interruption")
        return append(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(events, "append", interrupt_snapshot)
        with pytest.raises(RuntimeError, match="local snapshot interruption"):
            resume_thread(thread_id="t", loader=loader, graph_factory=factory)

    pending = loader.load_latest(thread_id="t")
    assert pending.next_node == "snapshot"
    restored = pending.to_state()
    assert restored["fact_scan_sequence"] == source.sequence
    assert restored["fact_scan_status"] == "scanned"
    (fact_id,) = restored["facts"]
    assert restored["facts"][fact_id]["evidence_refs"] == [event.event_id]

    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=loader, graph_factory=factory)

    snapshots = [event for event in events.iter_events("t") if event.event_type == EventType.ROUND_SNAPSHOT]
    assert len(snapshots) == 1
    snapshot = events.load_content(snapshots[0])
    assert snapshot["fact_ids"] == [fact_id]
    assert snapshot["fact_scan_status"] == "scanned"
    capsys.readouterr()
    assert cli.main(["--snapshot-reviews", "t"], runtime_directory=tmp_path) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "采集 · 已扫描" in lines
    assert "事实 · 当前 1 条 · 从此轮建立比较基线" in lines
    assert "理由 · Import count confirmed" in lines
    assert f"依据 · {fact_id} · rows_imported = 120 · {event.event_id}" in lines
    assert loader.load_latest(thread_id="t").to_state()["facts"] == restored["facts"]


def test_console_prints_live_titles_official_replies_and_committed_tool_status(tmp_path, monkeypatch, capsys):
    from web_agent.app import cli as cli

    @tool
    def local_fixture(value: str) -> str:
        """Return a synthetic result with either result status."""
        return json.dumps({"ok": value == "first-argument", "data": "tool-body-marker"})

    parts = []

    def first_recon(messages):
        parts.append(capsys.readouterr().out)
        assert parts[-1].endswith("\n侦察 · 1/5\n")
        return AIMessage(
            content="first reply\nsecond line",
            additional_kwargs={"reasoning_content": "private-fixture"},
            usage_metadata={
                "input_tokens": 2000, "output_tokens": 100, "total_tokens": 2100,
                "input_token_details": {"cache_read": 1000, "cache_creation": 10},
                "output_token_details": {"reasoning": 20},
            },
            tool_calls=[
                dict(id="a", name="local_fixture", args={"value": "first-argument"}),
                dict(id="b", name="local_fixture", args={"value": "second-argument"}),
            ],
        )

    def second_recon(messages):
        parts.append(capsys.readouterr().out)
        assert parts[-1].endswith("\n侦察 · 2/5\n")
        return AIMessage(content=[])

    primary = Primary([
        first_recon, second_recon,
        AIMessage(content='{"plan":"draft"}'), AIMessage(content='{"plan":"ready"}'),
        AIMessage(content="first execution"),
        AIMessage(content=[
            {"type": "reasoning", "reasoning": "private-block"},
            {"type": "text", "text": "review reply"},
        ]),
        AIMessage(content="next recon"),
        AIMessage(content='{"plan":"next draft"}'), AIMessage(content='{"plan":"next ready"}'),
        AIMessage(content="flag{local_fixture}"),
    ])

    def factory(*, persistence, entry_node):
        return build_graph(
            persistence=persistence, entry_node=entry_node, settings=ContextSettings(100000, 1000),
            services=services(primary, tools=[local_fixture]),
        )

    monkeypatch.setattr(cli, "_build_graph", factory)
    assert cli.main(["local-task", "--tip", ""], runtime_directory=tmp_path) == 0
    captured = capsys.readouterr()
    output = "".join([*parts, captured.out])
    assert "任务 ID:" in output and "python -m web_agent.main --resume" in output
    assert "输入 2,000 · 输出 100 · 推理 20 token · 缓存命中率 50.0%" in output
    assert "输入 未知 · 输出 未知 · 推理 未知 token · 缓存命中率 未知" in output
    assert "回复  first reply\n        second line" in output
    assert output.count('回复  {"plan":"draft"}') == 1
    assert output.count('回复  {"plan":"ready"}') == 1
    assert parts[1].count("工具  local_fixture") == output.count("工具  local_fixture") == 2
    assert "工具  local_fixture · 完成\n  工具  local_fixture · 失败" in parts[1]
    assert "执行 · 1/3" in output and "回复  first execution" in output
    assert output.index("校验 · 未通过 · 即将复盘") < output.index("快照 · 第 1 大轮") < output.index("执行后复盘 · 1/1")
    assert "回复  review reply\n\n已完成大轮 1/10\n\n侦察 · 1/5" in output
    assert "校验 · 通过" in output
    assert "运行结束，任务状态: 完成 · 已完成大轮 1" in output
    assert all(value not in output for value in (
        "first-argument", "second-argument", "tool-body-marker", "private-fixture", "private-block", "====",
    ))
    assert not captured.err


def test_production_overflow_never_calls_primary_and_resume_rechecks_budget(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    state = initial(long=True)
    state["messages"][-1].content = "recent" * 3000
    primary, summarizer = Primary([]), Summarizer(error=RuntimeError("unavailable"))
    def factory(entry):
        return build_graph(persistence=persistence, entry_node=entry, settings=ContextSettings(7000, 1000),
                           services=services(primary, summarizer))
    with pytest.raises(ContextBudgetExceeded):
        factory("recon").invoke(state, CONFIG)
    assert primary.calls == [] and loader.load_latest(thread_id="t").next_node == "context_recon"
    with pytest.raises(ContextBudgetExceeded):
        resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    assert primary.calls == []


def test_failed_compression_below_budget_continues_all_primary_stages(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    state = initial()
    summarizer = Summarizer(error=RuntimeError("test unavailable"))
    def first(messages):
        saved = loader.load_latest(thread_id="t").to_state()
        assert saved["context_control"]["failure_reason"] == "model_failed"
        assert saved["messages"] == state["messages"]
        return AIMessage(content="done")
    primary = Primary([first, AIMessage(content='{"plan":"draft"}'),
                       AIMessage(content='{"plan":"local"}'), AIMessage(content="flag{local_test_done}")])
    result = build_graph(
        persistence=persistence, settings=ContextSettings(100000, 1000, .001),
        services=services(primary, summarizer),
    ).invoke(state, CONFIG)
    assert result["success"] is True and len(primary.calls) == 4 and summarizer.calls == 1
    assert all("read_history" in [t.name for t in tools] for tools, _ in primary.bindings)
    assert result["epoch"] == 0


def test_large_history_uses_a_bounded_page_and_reaches_next_primary_call(tmp_path):
    events, persistence, loader = runtime(tmp_path)
    def lookup(messages):
        ref_message = next(m for m in messages if "[历史摘要引用]" in m.content)
        ref = json.loads(ref_message.content.splitlines()[1])
        return AIMessage(content="read", tool_calls=[dict(id="large-read", name="read_history", args=ref)])
    primary, summarizer = Primary([lookup, KeyboardInterrupt()]), Summarizer()
    graph = build_graph(
        persistence=persistence, settings=ContextSettings(10000, 1000),
        services=services(primary, summarizer),
    )
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(initial(long=True), CONFIG)
    saved = loader.load_latest(thread_id="t")
    assert saved.next_node == "recon" and len(primary.calls) == 2
    recalled = saved.to_state()["messages"][-1]
    assert isinstance(recalled, ToolMessage) and "ARCHIVED_BODY_" not in recalled.content
    assert json.loads(recalled.content)["data"]["next_cursor"]
    assert primary.calls[-1][-1].content.endswith(recalled.content)
    assert recalled.additional_kwargs["history_reference"]
    # 当前恢复点仅存引用描述符，恢复后可读取相同的页。
    raw_window = ContextSnapshotStore(events.blob_store).load_with_refs(content_ref=saved.context_ref)
    assert raw_window[-1][0].content == ""


def test_missing_configuration_rejected_before_default_services_initialize(tmp_path, monkeypatch):
    from web_agent.workflow import graph as workflow
    from web_agent.app import cli as cli
    _, persistence, _ = runtime(tmp_path)
    monkeypatch.delenv("CONTEXT_WINDOW", raising=False)
    monkeypatch.delenv("CONTEXT_OUTPUT_RESERVE", raising=False)
    def forbidden(*args, **kwargs):
        raise AssertionError("must not initialize services")
    monkeypatch.setattr(bootstrap, "load_services", forbidden)
    # 禁止读取本机 dotenv 值，使缺失配置分支可重复验证。
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda **kwargs: None)
    with pytest.raises(ValueError, match="CONTEXT_WINDOW"):
        cli._build_graph(persistence=persistence, entry_node="recon")


def test_cli_reports_budget_stop_after_snapshot_saved(tmp_path, monkeypatch, capsys):
    from web_agent.app import cli as cli
    def factory(*, persistence, entry_node):
        graph = build_graph(
            persistence=persistence, entry_node=entry_node,
            settings=ContextSettings(6000, 1000), services=services(Primary([])),
        )
        return graph
    monkeypatch.setattr(cli, "_build_graph", factory)
    monkeypatch.setattr(cli, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="t")))
    # 过长初始题目不能被摘要替换，必须保存后停止。
    code = cli.main(["x" * 8000, "--tip", ""], runtime_directory=tmp_path)
    assert code == 1
    assert "快照已保存" in capsys.readouterr().err
    _, _, loader = runtime(tmp_path)
    view = loader.load_latest(thread_id="t")
    assert view.next_node == "context_recon"
    assert "x" * 8000 in view.to_state()["messages"][1].content
