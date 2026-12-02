"""Shared synthetic fixtures; no test collection or external initialization."""
import json
from types import SimpleNamespace
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from web_agent.workflow import graph as workflow
from web_agent.workflow.nodes import round_record
from web_agent.runtime.rollback.summary import SUMMARY_SECTIONS
from web_agent.context.settings import ContextSettings
from web_agent.storage.events import EventType
from web_agent.domain.state import make_initial_state
from web_agent.tests.support.context_runtime import Primary
from web_agent.tests.support.context_runtime import runtime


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
