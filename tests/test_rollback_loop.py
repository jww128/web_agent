import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from web_agent import graph as workflow
from web_agent.branch_summary import SUMMARY_SECTIONS
from web_agent.context_runtime import ContextSettings, make_history_tool
from web_agent.event_store import EventType
from web_agent.execution import resume_thread
from web_agent.state import make_initial_state
from web_agent.tests.test_context_runtime import Primary, runtime


@tool
def fixture_import() -> str:
    """Return a fixed synthetic count without external side effects."""
    return json.dumps({"ok": True, "tool": "fixture_import", "data": {"rows": 12}})


class SummaryModel:
    def __init__(self, failure=None):
        self.calls = 0
        self.failure = failure

    def invoke(self, messages):
        self.calls += 1
        if self.failure == "timeout" and self.calls == 1:
            raise TimeoutError("synthetic timeout")
        if self.failure == "invalid":
            return AIMessage(content="{}")
        payload = json.loads(messages[-1].content)
        summary = {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Sample count confirmed.",
                                "fact_ids": payload["scope"]["fact_ids"], "event_ids": []}]
        return AIMessage(content=json.dumps(summary))


def primary_replies(eligible=True):
    def review(messages):
        payload = json.loads(messages[-1].content)
        return AIMessage(content=json.dumps({"progress": eligible, "reason": "Count reviewed",
                                             "fact_ids": [payload["facts"][0]["fact_id"]] if eligible else []}))

    plan = AIMessage(content='{"plan":"Review local records"}')
    post = AIMessage(content='{"review":"Count unchanged"}')
    first = [AIMessage(content="Import sample", tool_calls=[{"id": "fixture-call", "name": "fixture_import", "args": {}}]),
             AIMessage(content="Sample recorded"), plan, plan, AIMessage(content="Checked sample"), review, post]
    cycle = [AIMessage(content="Sample unchanged"), plan, plan, AIMessage(content="Checked sample"), post]
    return [*first, *cycle * 3]


def start_loop(tmp_path, monkeypatch, *, failure=None, interrupt_commit=False):
    events, persistence, loader = runtime(tmp_path)
    original_verify = workflow.verify_node

    def verify(state):
        if state["messages"][-1].content == "fixture completed":
            tier = state["tier"] + 1
            return {"success": True, "tier": tier, "round_records": [
                *state.get("round_records", []), workflow.round_record(state, tier=tier, outcome="success"),
            ]}
        return original_verify(state)

    monkeypatch.setattr(workflow, "verify_node", verify)
    secondary = SummaryModel(failure)
    tail = [KeyboardInterrupt()] if failure in ("invalid", "no_anchor") else [
        AIMessage(content='{"plan":"Review refreshed records"}'),
        AIMessage(content='{"plan":"Complete local fixture"}'), AIMessage(content="fixture completed"),
    ]
    primary = Primary([*primary_replies(eligible=failure != "no_anchor"), *tail])
    settings = ContextSettings(1000000, 1000, summary_input_limit=100000)

    def factory(entry):
        return workflow.build_graph(
            persistence=persistence, entry_node=entry, settings=settings,
            services=SimpleNamespace(model=primary, summarizer=secondary, recon_tools=[fixture_import], exploit_tools=[]),
            registered_fact_fields={"fixture_import": ("rows",)},
        )

    state = make_initial_state(target="sample", goal="Review local sample records", messages=[
        SystemMessage(id="fixture-system", content="Review local sample records."),
        HumanMessage(id="fixture-task", content="Keep the verified count and finish the fixture."),
    ])
    if interrupt_commit:
        append = events.append

        def interrupted(**kwargs):
            stop = kwargs.get("dedupe_key", "").startswith("checkpoint:node:rollback_prepare:")
            if interrupt_commit == "prepared":
                stop = kwargs["event_type"] == EventType.ROLLBACK_PREPARED
            if stop:
                if interrupt_commit == "after_commit":
                    append(**kwargs)
                raise OSError("fixture switch commit interrupted")
            return append(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(events, "append", interrupted)
            with pytest.raises(OSError, match="switch commit interrupted"):
                factory("recon").invoke(state, {"configurable": {"thread_id": "t"}, "recursion_limit": 1000})
    elif failure in ("invalid", "no_anchor"):
        with pytest.raises(KeyboardInterrupt):
            factory("recon").invoke(state, {"configurable": {"thread_id": "t"}, "recursion_limit": 1000})
    else:
        factory("recon").invoke(state, {"configurable": {"thread_id": "t"}, "recursion_limit": 1000})
    return events, persistence, loader, secondary, primary, settings


@pytest.mark.parametrize("failure", [None, "timeout"])
def test_runtime_reaches_context_switch_and_completes(tmp_path, monkeypatch, failure):
    events, _, loader, secondary, _, _ = start_loop(tmp_path, monkeypatch, failure=failure)
    result = loader.load_latest(thread_id="t").to_state()
    assert result["success"] is True
    assert result["branch_control"]["rollback_count"] == 1
    assert result["branch_control"]["branch_id"].startswith("branch:")
    assert result["epoch"] == 1
    assert secondary.calls == (2 if failure else 1)
    body = json.loads(result["messages"][2].content)
    assert body["closed_branches"][0]["continue_allowed"] is False
    assert body["closed_branches"][0]["branch_id"] == "root"
    assert set(body["summary_ref"]) == {"archive_event_id", "message_id"}
    recalled = make_history_tool(events).invoke({"name": "read_history", "id": "recall",
        "args": body["summary_ref"], "type": "tool_call"}, config={"configurable": {"thread_id": "t"}})
    assert "Sample count confirmed" in recalled.content


def test_failed_summary_continues_same_branch(tmp_path, monkeypatch, capsys):
    _, _, loader, secondary, _, _ = start_loop(tmp_path, monkeypatch, failure="invalid")
    result = loader.load_latest(thread_id="t").to_state()
    assert secondary.calls == 2
    assert result["branch_control"]["branch_id"] == "root"
    assert result["branch_control"]["rollback_count"] == 0
    assert result["branch_control"]["last_outcome"] == "invalid_summary"
    assert result["epoch"] == 0
    assert "回退取消" in capsys.readouterr().out


@pytest.mark.parametrize("interrupt_at", [True, "prepared", "after_commit"])
def test_resume_after_preparation_reuses_summary_and_counts_switch_once(tmp_path, monkeypatch, interrupt_at):
    _, _, loader, secondary, primary, settings = start_loop(tmp_path, monkeypatch, interrupt_commit=interrupt_at)
    before = loader.load_latest(thread_id="t")
    assert before.next_node == ("context_analyze" if interrupt_at == "after_commit" else "rollback_prepare")
    assert before.to_state()["branch_control"]["rollback_count"] == (1 if interrupt_at == "after_commit" else 0)
    assert secondary.calls == 1
    events, persistence, loader = runtime(tmp_path)

    def factory(entry):
        return workflow.build_graph(
            persistence=persistence, entry_node=entry, settings=settings,
            services=SimpleNamespace(model=primary, summarizer=secondary, recon_tools=[fixture_import], exploit_tools=[]),
            registered_fact_fields={"fixture_import": ("rows",)},
        )

    result = resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    assert result["success"] is True
    assert result["branch_control"]["rollback_count"] == 1
    assert secondary.calls == 1
    records = list(events.iter_events("t"))
    restored = resume_thread(thread_id="t", loader=loader, graph_factory=factory)
    assert restored == result
    assert list(events.iter_events("t")) == records
    assert len([event for event in records if event.event_type == EventType.ROLLBACK_PREPARED]) == 1


def test_no_eligible_snapshot_continues_without_summarizing(tmp_path, monkeypatch, capsys):
    _, _, loader, secondary, _, _ = start_loop(tmp_path, monkeypatch, failure="no_anchor")
    state = loader.load_latest(thread_id="t").to_state()
    assert state["branch_control"]["last_outcome"] == "no_usable_snapshot"
    assert state["branch_control"]["rollback_count"] == 0 and secondary.calls == 0
    assert state["stall_count"] == 3
    assert "暂无可用快照" in capsys.readouterr().out
