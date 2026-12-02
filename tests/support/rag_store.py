"""Shared synthetic fixtures; no test collection or external initialization."""
from langchain_core.messages import HumanMessage, SystemMessage
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.rag.client import RagQueryResult, RagSettings
from web_agent.rag.store import RagKnowledgeStore
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import make_initial_state
from web_agent.runtime.state_projector import StateProjector
from web_agent.tests.support.rag_client import card


class Client:
    def __init__(self, *hits, result=None, error=None, settings=None):
        self.settings = settings or RagSettings(enabled=True)
        self.result = result if result is not None else RagQueryResult("ready", hits=hits or (card(),))
        self.error = error
        self.calls = []

    def query(self, query, limit=3, category=None):
        self.calls.append((query, limit, category))
        if self.error:
            raise self.error
        return self.result


class Harness:
    def __init__(self, path, *, thread="fixture", branch="branch-a"):
        self.thread = thread
        self.events = EventStore(path / "events.sqlite3", BlobStore(path / "blobs"))
        self.checkpoints = CheckpointStore(self.events)
        self.persistence = NodePersistence(NodeOutputRecorder(EventRecorder(self.events)), StateProjector(),
                                           self.checkpoints, ContextSnapshotStore(self.events.blob_store))
        self.loader = RecoveryLoader(self.checkpoints, MessageRebuilder(self.events), self.persistence.context_snapshots)
        self.store = RagKnowledgeStore(self.events)
        if self.checkpoint is None:
            state = make_initial_state(target="sample records", goal="Review sample records", messages=[
                SystemMessage(id="initial-system", content="Review local records."),
                HumanMessage(id="initial-task", content="Check the synthetic count."),
            ])
            state.update(tier=1, branch_control={"branch_id": branch}, facts={
                "sample-fact": {"kind": "verified", "summary": "count = 12", "supersedes": [],
                                "created_at": "2026-01-01T00:00:00Z"},
            })
            self.persistence.commit(thread_id=thread, node_name="fixture:initial", state_before=state,
                                    update={}, next_node_resolver=fixed_next_node("fixture"))

    @property
    def checkpoint(self):
        return self.checkpoints.load_latest(thread_id=self.thread)

    @property
    def state(self):
        return self.loader.load_latest(thread_id=self.thread).to_state()

    def commit(self, update, key):
        return self.persistence.commit(thread_id=self.thread, node_name="fixture:" + key,
                                       state_before=self.state, update=update,
                                       next_node_resolver=fixed_next_node("fixture"))

    def query(self, client=None, key="request-1", **options):
        return self.store.query_once(thread_id=self.thread, request_key=key,
                                     checkpoint_event_id=self.checkpoint.event_id,
                                     client=client or Client(), **options)

    def select(self, batch, keys=None, key="choice-1"):
        return self.store.record_selection(thread_id=self.thread, checkpoint_event_id=self.checkpoint.event_id,
                                            batch_event_id=batch.event_id, selection_key=key, keys=keys)

    def prepare(self, selection, **options):
        return self.store.prepare_selected(thread_id=self.thread, checkpoint_event_id=self.checkpoint.event_id,
                                            selection_event_id=selection.event_id, **options)


def active_selection(harness, client=None, keys=None, suffix="1"):
    batch = harness.query(client, key="request-" + suffix)
    harness.commit(batch.as_update(), "batch-" + suffix)
    selection = harness.select(batch, ["K1"] if keys is None else keys, key="choice-" + suffix)
    harness.commit(selection.as_update(), "choice-" + suffix)
    return batch, selection
