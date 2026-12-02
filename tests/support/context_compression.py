"""Shared synthetic fixtures; no test collection or external initialization."""
import json
from copy import deepcopy
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import make_initial_state
from web_agent.runtime.state_projector import StateProjector


def summary(text):
    return json.dumps(dict(target_info=text, attempts="done", leads="pending", knowledge="keep"), ensure_ascii=False)


class Model:
    def __init__(self, response=None, error=None):
        self.response = response if response is not None else AIMessage(content=summary("VERSION_ONE"))
        self.error = error
        self.calls = []

    def invoke(self, messages):
        self.calls.append(deepcopy(messages))
        if self.error is not None:
            raise self.error
        return self.response


def store(tmp_path):
    return EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))


def initial():
    return make_initial_state(target="local", goal="task", messages=[
        SystemMessage(id="system", content="FIXED_SYSTEM\n{unchanged}"),
        HumanMessage(id="task", content="INITIAL_TASK\n{full original}"),
        AIMessage(id="old", content="FULL_PROCESS_" + "x" * 1500),
        AIMessage(id="tail", content="RECENT_CONTENT_NOT_FOR_SUMMARY"),
    ])


def applied(state, update):
    after = {**state, **{k: v for k, v in update.items() if k != "messages"}}
    after["messages"] = add_messages(state["messages"], update.get("messages", []))
    return after


def commit(events, state, result, next_node="next"):
    persistence = NodePersistence(
        NodeOutputRecorder(EventRecorder(events)), StateProjector(),
        CheckpointStore(events), ContextSnapshotStore(events.blob_store),
    )
    return persistence.commit(
        thread_id="t", node_name="compress", state_before=state,
        update=result.as_update(state), next_node_resolver=fixed_next_node(next_node),
    )


def restore(events):
    return RecoveryLoader(
        CheckpointStore(events), MessageRebuilder(events), ContextSnapshotStore(events.blob_store),
    ).load_latest(thread_id="t")
