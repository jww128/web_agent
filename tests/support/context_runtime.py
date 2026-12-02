"""Shared synthetic fixtures; no test collection or external initialization."""
import json
from copy import deepcopy
from types import SimpleNamespace
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from web_agent.context.builders import build_context
from web_agent.context.runtime import ContextBoundary
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import make_initial_state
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
