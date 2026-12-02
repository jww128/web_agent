import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from web_agent.workflow import graph as workflow
from web_agent.workflow.nodes import round_record
from web_agent.runtime.rollback.summary import SUMMARY_SECTIONS
from web_agent.context.settings import ContextSettings
from web_agent.tools.packs.knowledge.history import make_history_tool
from web_agent.context.builders import build_context
from web_agent.context.compression import _ContextCompressor
from web_agent.storage.events import EventType
from web_agent.runtime.execution import resume_thread
from web_agent.domain.state import make_initial_state
from web_agent.tests.test_context_runtime import Primary, Summarizer, apply, runtime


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
                *state.get("round_records", []), round_record(state, tier=tier, outcome="success"),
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
def test_runtime_reaches_context_switch_and_completes(tmp_path, monkeypatch, capsys, failure):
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
    output = capsys.readouterr().out
    stages = ["快照 · 第 4 大轮", "回退触发", "快照选择", "回退准备 · 分支 root",
              "分支总结 · 批次 1 · 第 1/2 次 · 开始", "候选窗口 · 开始组装与检查", "候选预检",
              "候选窗口 · 准备完成", "回退提交 · 开始保存", "回退完成 · root →"]
    positions = [output.index(stage) for stage in stages]
    assert positions == sorted(positions)
    assert output.count("回退完成 ·") == 1
    assert "连续 3/3 大轮无新增" in output
    if failure == "timeout":
        assert "摘要超时（summary_timeout）" in output
        assert "分支总结 · 批次 1 · 第 2/2 次 · 开始" in output
        assert "synthetic timeout" not in output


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
def test_resume_after_preparation_reuses_summary_and_counts_switch_once(tmp_path, monkeypatch, capsys, interrupt_at):
    _, _, loader, secondary, primary, settings = start_loop(tmp_path, monkeypatch, interrupt_commit=interrupt_at)
    interrupted_output = capsys.readouterr().out
    assert "回退完成 ·" not in interrupted_output
    if interrupt_at != "prepared":
        assert "回退提交 · 异常 · OSError" in interrupted_output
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
    recovered_output = capsys.readouterr().out
    if interrupt_at == "prepared":
        assert "分支总结 · 复用已保存的分批总结" in recovered_output
    elif interrupt_at is True:
        assert "回退恢复 · 复用已保存候选窗口" in recovered_output
    else:
        assert "回退准备 ·" not in recovered_output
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


def test_closed_branch_constraint_survives_later_normal_compression(tmp_path, monkeypatch):
    events, _, loader, _, _, _ = start_loop(tmp_path, monkeypatch)
    state = loader.load_latest(thread_id="t").to_state()
    assert not any((message.id or "").startswith("closed-branches:") for message in build_context(state))
    state["messages"].extend(AIMessage(id=f"later-{index}", content="Additional local record") for index in range(14))
    compressed = _ContextCompressor(events, Summarizer()).prepare(thread_id="t", state=state)
    assert compressed.status == "ready"
    updated = apply(state, compressed.as_update(state))
    assert not any((message.id or "").startswith("candidate-handoff:") for message in updated["messages"])
    outgoing = build_context(updated)
    guards = [message for message in outgoing if (message.id or "").startswith("closed-branches:")]
    assert len(guards) == 1
    assert json.loads(guards[0].content)["closed_branches"] == state["branch_control"]["closed_branches"]
    assert build_context(updated) == outgoing
