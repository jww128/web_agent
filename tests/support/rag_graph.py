"""Shared synthetic fixtures; no test collection or external initialization."""
import json
from copy import deepcopy
from types import SimpleNamespace
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from web_agent.workflow import graph as workflow
from web_agent.context.settings import ContextSettings
from web_agent.rag.runtime import RagPolicy
from web_agent.tests.support.context_runtime import Summarizer
from web_agent.domain.state import make_initial_state


CONFIG = {"configurable": {"thread_id": "t"}, "recursion_limit": 1000}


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
