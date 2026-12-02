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
from web_agent.tests.support.context_runtime import Primary
from web_agent.tests.support.context_runtime import Summarizer
from web_agent.tests.support.context_runtime import apply
from web_agent.tests.support.context_runtime import runtime
from web_agent.tests.support.rollback_loop import fixture_import, SummaryModel, primary_replies, start_loop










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
