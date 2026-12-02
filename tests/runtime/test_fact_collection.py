from web_agent.app import bootstrap
from web_agent.workflow.nodes import round_record
"""Offline observation intake and ordinary startup wiring with synthetic results."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from web_agent.workflow import graph as workflow
from web_agent.app import cli as cli
from web_agent.storage.events import EventType
from web_agent.runtime.execution import resume_thread
from web_agent.domain.fact_fields import DEFAULT_FACT_FIELDS, configured_fact_fields
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference
from web_agent.runtime.snapshots.review import snapshot_review_lines
from web_agent.domain.state import make_initial_state
from web_agent.runtime.state_projector import StateProjector
from web_agent.runtime.facts import collect_committed_facts, extract_verified_facts
from web_agent.tests.support.context_runtime import Primary
from web_agent.tests.support.context_runtime import runtime
from web_agent.tests.support.rollback_loop import SummaryModel


def record_observation(persistence, index, *, url="https://sample.invalid/records", text="sample A",
                       args=None, data=None, status="success", name="http_request", content=None):
    recorder = persistence.event_bridge.recorder
    call_id = f"sample-call-{index}"
    recorder.record_message(thread_id="t", message=AIMessage(
        id=f"sample-request-{index}", content="", tool_calls=[
            {"name": name, "id": call_id, "args": {"url": url} if args is None else args},
        ],
    ))
    result, *_ = recorder.record_message(thread_id="t", message=ToolMessage(
        id=f"sample-result-{index}", name=name, tool_call_id=call_id, status=status,
        content=content if content is not None else json.dumps({
            "ok": status == "success", "tool": name,
            "data": {"url": url, "status": 200, "text": text} if data is None else data,
        }),
    ))
    return result


def collect(events, persistence, *, state=None, after=0):
    checkpoint = persistence.checkpoint_store.save(
        thread_id="t", checkpoint_key=f"scan-{events.get_latest_event('t').sequence}",
        state=state or {}, next_node="verify",
    )
    stats = {}
    facts = collect_committed_facts(events, thread_id="t", checkpoint_event_id=checkpoint.event_id,
                                    after_sequence=after, registered_fields=DEFAULT_FACT_FIELDS, diagnostics=stats)
    return facts, stats, checkpoint


@pytest.mark.parametrize("value", [None, "", "  "])
def test_absent_or_blank_configuration_enables_defaults(value):
    resolved = configured_fact_fields(value)
    assert resolved == DEFAULT_FACT_FIELDS
    assert resolved is not DEFAULT_FACT_FIELDS


def test_explicit_configuration_replaces_defaults_and_can_disable():
    assert configured_fact_fields("{}") == {}
    assert configured_fact_fields('{"sample_import":["rows","rows"]}') == {"sample_import": ("rows",)}
    for invalid in ("[]", '{"sample_import":"rows"}', '{"sample_import":[null]}', "{"):
        with pytest.raises(ValueError):
            configured_fact_fields(invalid)


def test_repeated_observation_correction_and_return_to_old_value(tmp_path):
    events, persistence, _ = runtime(tmp_path)
    facts, cursor, text_ids = {}, 0, []
    for index, text in enumerate(("sample A", "sample A", "sample B", "sample A")):
        result = record_observation(persistence, index, text=text)
        update, stats, checkpoint = collect(events, persistence, state={"facts": facts}, after=cursor)
        assert stats["scanned"] == 1
        assert stats["admitted"] == (2 if index == 0 else 0 if index == 1 else 1)
        assert stats["duplicate"] == (0 if index == 0 else 2 if index == 1 else 1)
        prior = dict(facts)
        facts.update(update)
        assert all(facts[key] == value for key, value in prior.items())
        if index != 1:
            current = next(fact for fact in update.values() if fact["summary"].startswith("text ="))
            assert current["evidence_refs"] == [result.event_id]
            assert current["supersedes"] == ([] if not text_ids else [text_ids[-1]])
            text_ids.append(current["id"])
        cursor = checkpoint.sequence
    assert len(facts) == 4 and len(set(text_ids)) == 3
    links = [events.load_content(event) for event in events.iter_events("t")
             if event.event_type == EventType.FACT_EVIDENCE]
    assert len(links) == 8
    assert sum(link["fact_id"] == text_ids[0] for link in links) == 2


@pytest.mark.parametrize("different", ["url", "arguments"])
def test_different_resources_and_request_variants_are_not_merged(tmp_path, different):
    events, persistence, _ = runtime(tmp_path)
    record_observation(persistence, 1)
    changes = {"url": "https://sample.invalid/other"} if different == "url" else {
        "args": {"url": "https://sample.invalid/records", "method": "HEAD"},
    }
    record_observation(persistence, 2, **changes)
    facts, stats, _ = collect(events, persistence)
    assert len(facts) == stats["admitted"] == 4 and stats["duplicate"] == 0
    assert all(not fact["supersedes"] for fact in facts.values())


@pytest.mark.parametrize(("kwargs", "category"), [
    ({"status": "error"}, "failed"),
    ({"name": "sample_import"}, "unregistered"),
    ({"content": "{"}, "invalid_result"),
    ({"data": {"status": 200}}, "missing_scope"),
    ({"data": {"url": "https://sample.invalid/records", "status": None}}, "invalid_fields"),
])
def test_skipped_results_have_diagnostics(tmp_path, kwargs, category):
    events, persistence, _ = runtime(tmp_path)
    record_observation(persistence, 1, **kwargs)
    facts, stats, _ = collect(events, persistence)
    assert facts == {} and stats[category] > 0 and stats["scanned"] == 1


def test_scan_after_call_and_recovery_reuses_evidence_links(tmp_path):
    events, persistence, _ = runtime(tmp_path)
    result = record_observation(persistence, 1)
    # Start the cursor after the call but before its result.
    facts, stats, source = collect(events, persistence, after=result.sequence - 1)
    assert len(facts) == 2
    first_links = [event for event in events.iter_events("t") if event.event_type == EventType.FACT_EVIDENCE]
    reopened, _, _ = runtime(tmp_path)
    repeated = collect_committed_facts(reopened, thread_id="t", checkpoint_event_id=source.event_id,
                                       after_sequence=result.sequence - 1, registered_fields=DEFAULT_FACT_FIELDS)
    assert repeated == facts
    assert [event for event in reopened.iter_events("t") if event.event_type == EventType.FACT_EVIDENCE] == first_links
    assert extract_verified_facts(reopened, thread_id="t", checkpoint_event_id=source.event_id,
                                  evidence=result.event_id, registered_fields=DEFAULT_FACT_FIELDS) == facts


@pytest.mark.parametrize(("name", "data", "fields"), [
    ("raw_http_request", {"url": "https://sample.invalid/records", "status": 200, "text": "Sample"}, 2),
    ("source_reader", {"url": "https://sample.invalid/records", "status": 200, "lines": "Sample", "start_line": 1}, 2),
    ("browser", {"url": "https://sample.invalid/records", "title": "Sample", "text": "Record"}, 2),
])
def test_other_default_result_contracts(tmp_path, name, data, fields):
    events, persistence, _ = runtime(tmp_path)
    record_observation(persistence, 1, name=name, data=data)
    facts, stats, _ = collect(events, persistence)
    assert len(facts) == stats["admitted"] == fields


def test_legacy_facts_are_not_rewritten_on_rescan(tmp_path):
    events, persistence, _ = runtime(tmp_path)
    record_observation(persistence, 1)
    initial, _, _ = collect(events, persistence)
    legacy = {key: {field: value for field, value in fact.items() if not field.startswith("observation_")}
              for key, fact in initial.items()}
    update, stats, _ = collect(events, persistence, state={"facts": legacy})
    assert update == {} and stats["duplicate"] == 2
    projected = StateProjector().apply(state_before={"facts": legacy}, update={"facts": update})
    assert projected["facts"] == legacy


def test_invalid_configuration_fails_before_loading_services(tmp_path, monkeypatch):
    from web_agent.context.settings import ContextSettings

    _, persistence, _ = runtime(tmp_path)
    monkeypatch.setenv("WEB_AGENT_FACT_FIELDS", "[]")

    def forbidden(settings):
        raise AssertionError("services must not be initialized")

    monkeypatch.setattr(bootstrap, "load_services", forbidden)
    with pytest.raises(ValueError, match="WEB_AGENT_FACT_FIELDS"):
        workflow.build_graph(persistence=persistence, settings=ContextSettings(1000000, 1000))


def test_default_fact_admission_after_archive(tmp_path):
    events, persistence, _ = runtime(tmp_path)
    result = record_observation(persistence, 1)
    archived_reply = ToolMessage(id="sample-result-1", name="http_request", tool_call_id="sample-call-1",
                                 content=events.load_content(result))
    archive = _HistoryArchiveStore(events).archive(thread_id="t", archive_key="sample-archive", keep_recent=0, messages=[
        SystemMessage(id="sample-system", content="Review local records."),
        HumanMessage(id="sample-task", content="Read sample."),
        AIMessage(id="sample-request-1", content="", tool_calls=[
            {"name": "http_request", "id": "sample-call-1", "args": {"url": "https://sample.invalid/records"}},
        ]), archived_reply,
    ])
    facts, _, source = collect(events, persistence)
    extracted = extract_verified_facts(events, thread_id="t", checkpoint_event_id=source.event_id,
        evidence=_HistoryReference(archive.event_id, archived_reply.id), registered_fields=DEFAULT_FACT_FIELDS)
    assert extracted == facts and len(facts) == 2


@tool("http_request")
def sample_observation(url: str) -> str:
    """Return synthetic local data; never create a network client."""
    return json.dumps({"ok": True, "tool": "http_request",
                       "data": {"url": url, "status": 200, "text": "Sample record"}})


@pytest.mark.parametrize("interrupt", [False, True])
def test_ordinary_startup_collects_repeats_and_rolls_back(tmp_path, monkeypatch, capsys, interrupt):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("WEB_AGENT_FACT_FIELDS", raising=False)
    for key, value in {"CONTEXT_WINDOW": "1000000", "CONTEXT_OUTPUT_RESERVE": "1000",
                       "CONTEXT_TRIGGER_RATIO": "0.8", "SUMMARY_MAX_INPUT_TOKENS": "100000",
                       "SUMMARY_MAX_OUTPUT_TOKENS": "2048", "COMPRESSION_RETRY_MESSAGES": "12"}.items():
        monkeypatch.setenv(key, value)
    events, persistence, loader = runtime(tmp_path)
    plan = AIMessage(content='{"plan":"Review local records"}')
    post = AIMessage(content='{"review":"Record unchanged"}')

    def review(messages):
        payload = json.loads(messages[-1].content)
        return AIMessage(content=json.dumps({"progress": True, "reason": "Observed sample record",
                                             "fact_ids": [payload["facts"][0]["fact_id"]]}))

    replies = []
    for index in range(4):
        replies.extend([AIMessage(content="Read sample", tool_calls=[
            {"id": f"observation-{index}", "name": "http_request", "args": {"url": "https://sample.invalid/records"}},
        ]), AIMessage(content="Recorded sample"), plan, plan, AIMessage(content="Checked sample")])
        if index == 0:
            replies.append(review)
        replies.append(post)
    replies.extend([plan, plan, AIMessage(content="sample completed")])
    original_verify = workflow.verify_node

    def verify(state):
        if state["messages"][-1].content == "sample completed":
            tier = state["tier"] + 1
            return {"success": True, "tier": tier, "round_records": [
                *state.get("round_records", []), round_record(state, tier=tier, outcome="success"),
            ]}
        return original_verify(state)

    monkeypatch.setattr(workflow, "verify_node", verify)
    primary, secondary = Primary(replies), SummaryModel()
    monkeypatch.setattr(bootstrap, "load_services", lambda settings: SimpleNamespace(
        model=primary, summarizer=secondary, recon_tools=[sample_observation], exploit_tools=[],
    ))

    def factory(entry):
        return cli._build_graph(persistence=persistence, entry_node=entry)

    state = make_initial_state(target="sample", goal="Review local records", messages=[
        SystemMessage(id="sample-system", content="Review local records."),
        HumanMessage(id="sample-task", content="Record observations."),
    ])
    if interrupt:
        append = events.append

        def stop_before_verify_commit(**kwargs):
            if kwargs.get("dedupe_key", "").startswith("checkpoint:node:verify:"):
                raise OSError("sample commit interruption")
            return append(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(events, "append", stop_before_verify_commit)
            with pytest.raises(OSError, match="sample commit interruption"):
                factory("recon").invoke(state, {"configurable": {"thread_id": "t"}, "recursion_limit": 1000})
        assert loader.load_latest(thread_id="t").next_node == "verify"
        # Reopen stores and resume from the ordinary entry without replaying the tool.
        events, persistence, loader = runtime(tmp_path)
        resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    else:
        factory("recon").invoke(state, {"configurable": {"thread_id": "t"}, "recursion_limit": 1000})
    result = loader.load_latest(thread_id="t").to_state()
    assert result["success"] is True and loader.load_latest(thread_id="t").next_node is None
    assert result["branch_control"]["rollback_count"] == 1 and result["epoch"] == 1
    assert len(result["facts"]) == 2 and secondary.calls == 1
    snapshots = [events.load_content(event) for event in events.iter_events("t") if event.event_type == EventType.ROUND_SNAPSHOT]
    assert len(snapshots) == 5 and all(item["fact_scan_status"] == "scanned" for item in snapshots)
    assert [item["fact_scan_stats"]["admitted"] for item in snapshots] == [2, 0, 0, 0, 0]
    assert [item["fact_scan_stats"]["duplicate"] for item in snapshots] == [0, 2, 2, 2, 0]
    assert len([event for event in events.iter_events("t") if event.event_type == EventType.TOOL_RESULT]) == 4
    assert len([event for event in events.iter_events("t") if event.event_type == EventType.FACT_EVIDENCE]) == 8
    output = capsys.readouterr().out
    assert "事实采集 · 已启用 · 内置默认" in output and "重复观察 2 条" in output
    assert "连续 3/3 大轮无新增" in output and "回退完成 · root →" in output
    report = "\n".join(snapshot_review_lines(events, "t"))
    assert "采集统计 · 扫描结果 1 个 · 入账 2 条" in report and "采集 · 未启用" not in report
