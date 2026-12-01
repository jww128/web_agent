"""Synthetic knowledge and isolated stores; no model, network or real library."""

import json
from copy import deepcopy

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from web_agent.domain.history import _reference
from web_agent.storage.history.pages import render_page
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.rag.client import RagQueryResult, RagSettings
from web_agent.rag.store import RagKnowledgeStore
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import make_initial_state
from web_agent.runtime.state_projector import StateProjector
from web_agent.tests.test_rag_client import card


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("offline RAG storage test attempted a connection")
    monkeypatch.setattr("socket.create_connection", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)
    monkeypatch.setattr("socket.getaddrinfo", unexpected)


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


def test_archive_and_node_commit_smoke_reopen_preserves_window_state_and_facts(tmp_path):
    harness = Harness(tmp_path)
    facts = deepcopy(harness.state["facts"])
    batch, selection = active_selection(harness)
    assert [item["key"] for item in batch.candidates] == ["K1"]
    prepared = harness.prepare(selection)
    assert prepared.payload["items"][0]["mode"] == "full"
    assert harness.state["rag_control"] == {}  # preparing is not a window commit
    update = prepared.as_update(harness.state)
    assert len(update["messages"]) == 1 and len(update["messages"][0].content.encode("utf-8")) <= 8192
    harness.commit(update, "prepared-1")
    reopened = Harness(tmp_path)
    assert reopened.state["rag_context"]["prepared_event_id"] == prepared.event_id
    assert reopened.state["rag_control"]["provided_versions"] == list(prepared.provided_versions)
    assert reopened.state["messages"][-1].content == update["messages"][0].content
    assert reopened.state["facts"] == facts and reopened.state["stall_count"] == 0
    assert reopened.store.read_candidate(thread_id="fixture", batch_event_id=batch.event_id, key="K1")["Situation"] == card()["Situation"]


def test_score_order_are_batch_specific_but_identical_versions_share_archive(tmp_path):
    harness = Harness(tmp_path)
    first = harness.query(Client(card(score=0.8)))
    second = harness.query(Client(card(score=0.5)), key="request-2")
    assert first.candidates[0]["reference"] == second.candidates[0]["reference"]
    assert first.candidates[0]["score"] == 0.8 and second.candidates[0]["score"] == 0.5
    assert sum(event.event_type == EventType.MESSAGE_ARCHIVE for event in harness.events.iter_events("fixture")) == 1
    archived = harness.store.read_candidate(thread_id="fixture", batch_event_id=first.event_id, key="K1")
    assert "score" not in archived


@pytest.mark.parametrize("change", ["body", "metadata", "identity"])
def test_full_snapshot_versions_coexist_without_overwriting(tmp_path, change):
    harness = Harness(tmp_path)
    original = card()
    modified = deepcopy(original)
    if change == "body":
        modified.update(Action="复核本地记录字段。", record_hash="d" * 64)
    elif change == "metadata":
        modified["source_ranges"] = [[2, 4]]
    else:
        modified.update(source_ref="knowledge/another-example.md", identity_hash="d" * 64)
    first = harness.query(Client(original))
    second = harness.query(Client(modified), key="request-2")
    assert first.candidates[0]["snapshot_hash"] != second.candidates[0]["snapshot_hash"]
    for batch, expected in ((first, original), (second, modified)):
        actual = harness.store.read_candidate(thread_id="fixture", batch_event_id=batch.event_id, key="K1")
        assert actual == {key: value for key, value in expected.items() if key != "score"}


def test_same_situation_different_actions_and_duplicate_hits(tmp_path):
    harness = Harness(tmp_path)
    first = card()
    other = card(id="sample.record.fields", identity_hash="d" * 64, record_hash="e" * 64, Action="复核本地记录字段。")
    batch = harness.query(Client(first, first, other))
    assert [item["key"] for item in batch.candidates] == ["K1", "K2"]
    assert batch.candidates[0]["snapshot_hash"] != batch.candidates[1]["snapshot_hash"]


def test_request_finish_reused_even_before_state_commit_and_after_reopen(tmp_path):
    harness = Harness(tmp_path)
    source = harness.checkpoint.event_id
    client = Client()
    first = harness.query(client)
    reopened = Harness(tmp_path)
    replay_client = Client(error=AssertionError("must not query twice"))
    second = reopened.store.query_once(thread_id="fixture", request_key="request-1", checkpoint_event_id=source,
                                        client=replay_client)
    assert first == second and len(client.calls) == 1 and replay_client.calls == []


@pytest.mark.parametrize("changed", ["query", "limit", "category", "settings", "checkpoint"])
def test_request_key_cannot_silently_rebind(tmp_path, changed):
    harness = Harness(tmp_path)
    harness.query()
    arguments = {"query": "different"} if changed == "query" else {}
    client = Client()
    if changed == "limit":
        arguments["limit"] = 3
    elif changed == "category":
        arguments["category"] = "unknown"
    elif changed == "settings":
        client = Client(settings=RagSettings(enabled=True, timeout_seconds=12))
    elif changed == "checkpoint":
        harness.commit({}, "new-source")
    with pytest.raises(ValueError, match="identity collision"):
        harness.query(client, **arguments)
    assert client.calls == []


def test_only_start_record_is_unknown_and_never_replayed(tmp_path):
    harness = Harness(tmp_path)
    interrupted = Client(error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        harness.query(interrupted)
    reopened = Harness(tmp_path)
    client = Client(error=AssertionError("unknown query must not replay"))
    batch = reopened.query(client)
    assert batch.status == "unknown" and batch.event_id is None and batch.candidates == ()
    assert len(interrupted.calls) == 1 and client.calls == []
    reopened.commit(batch.as_update(), "unknown")
    assert reopened.state["rag_context"]["status"] == "unknown"


@pytest.mark.parametrize("phase", [EventType.RAG_QUERY_STARTED, EventType.RAG_QUERY_FINISHED])
def test_request_publish_failure_obeys_known_execution_boundary(tmp_path, monkeypatch, phase):
    harness = Harness(tmp_path)
    append = harness.events.append

    def fail(**arguments):
        if arguments["event_type"] == phase:
            raise OSError("synthetic storage failure")
        return append(**arguments)

    monkeypatch.setattr(harness.events, "append", fail)
    first_client = Client()
    with pytest.raises(OSError):
        harness.query(first_client)
    reopened = Harness(tmp_path)
    second_client = Client()
    batch = reopened.query(second_client)
    if phase == EventType.RAG_QUERY_STARTED:
        assert batch.status == "ready" and first_client.calls == [] and len(second_client.calls) == 1
    else:
        assert batch.status == "unknown" and len(first_client.calls) == 1 and second_client.calls == []


@pytest.mark.parametrize("result", [RagQueryResult("empty"), RagQueryResult("disabled"),
                                    RagQueryResult("error", error_kind="timeout")])
def test_terminal_nonready_result_is_recorded_and_reused(tmp_path, result):
    harness = Harness(tmp_path)
    client = Client(result=result)
    batch = harness.query(client)
    assert batch.status == result.status and batch.candidates == ()
    assert harness.query(client) == batch and len(client.calls) == 1


def test_missing_query_context_skips_client(tmp_path):
    harness = Harness(tmp_path)
    # Use an isolated old-format checkpoint without facts.
    source = harness.checkpoints.save(thread_id="empty", checkpoint_key="initial", state={}, next_node="fixture")
    client = Client(error=AssertionError("no input"))
    batch = harness.store.query_once(thread_id="empty", request_key="empty-request", checkpoint_event_id=source.event_id,
                                    client=client)
    assert batch.status == "insufficient_context" and client.calls == []


def test_stale_source_cannot_start_a_new_query(tmp_path):
    harness = Harness(tmp_path)
    old = harness.checkpoint.event_id
    harness.commit({}, "new-source")
    client = Client()
    with pytest.raises(ValueError, match="latest committed"):
        harness.store.query_once(thread_id="fixture", request_key="stale", checkpoint_event_id=old, client=client)
    assert client.calls == []


def test_selection_requires_committed_active_batch_and_keeps_valid_order(tmp_path):
    harness = Harness(tmp_path)
    other = card(id="sample.record.fields", identity_hash="d" * 64)
    batch = harness.query(Client(card(), other))
    with pytest.raises(ValueError, match="committed range"):
        harness.select(batch, ["K1"])
    harness.commit(batch.as_update(), "batch")
    selected = harness.select(batch, ["K2", "unknown", "K1", "K2", 1])
    assert selected.keys == ("K2", "K1") and selected.rejected == 2
    assert harness.select(batch, ["K2", "unknown", "K1", "K2", 1]) == selected
    with pytest.raises(ValueError, match="collision"):
        harness.select(batch, ["K1"])


@pytest.mark.parametrize("keys,rejected", [(None, 0), ([], 0), (["unknown"], 1), ("K1", 1), ([{}], 1)])
def test_missing_or_invalid_choices_do_not_invent_selections(tmp_path, keys, rejected):
    harness = Harness(tmp_path)
    batch = harness.query()
    harness.commit(batch.as_update(), "batch")
    choice = harness.select(batch, keys)
    assert choice.keys == () and choice.rejected == rejected
    harness.commit(choice.as_update(), "choice")
    prepared = harness.prepare(choice)
    assert prepared.payload["items"] == [] and prepared.provided_versions == ()


def test_short_keys_cannot_escape_the_active_batch_or_thread(tmp_path):
    harness = Harness(tmp_path)
    first = harness.query()
    second = harness.query(key="request-2")
    harness.commit(second.as_update(), "batch-2")
    with pytest.raises(ValueError, match="active batch"):
        harness.select(first, ["K1"])
    other = Harness(tmp_path, thread="other", branch="branch-a")
    with pytest.raises(ValueError):
        other.select(second, ["K1"])
    with pytest.raises(ValueError):
        other.store.read_candidate(thread_id="other", batch_event_id=second.event_id, key="K1")


def test_preparation_requires_selection_commit_and_same_branch(tmp_path):
    harness = Harness(tmp_path)
    batch = harness.query()
    harness.commit(batch.as_update(), "batch")
    choice = harness.select(batch, ["K1"])
    with pytest.raises(ValueError, match="committed range"):
        harness.prepare(choice)
    harness.commit(choice.as_update(), "choice")
    harness.commit({"branch_control": {"branch_id": "branch-b"}}, "new-branch")
    with pytest.raises(ValueError, match="active selection"):
        harness.prepare(choice)


def test_repeat_version_in_same_branch_returns_reference_but_metadata_change_is_new(tmp_path):
    harness = Harness(tmp_path)
    _, first = active_selection(harness)
    prepared = harness.prepare(first)
    harness.commit(prepared.as_update(harness.state), "prepared-1")
    _, second = active_selection(harness, suffix="2")
    repeated = harness.prepare(second)
    assert repeated.payload["items"][0]["mode"] == "reference"
    assert repeated.payload["items"][0]["reason"] == "already_provided"
    assert repeated.provided_versions == ()
    _, third = active_selection(harness, Client(card(source_ranges=[[2, 4]])), suffix="3")
    assert harness.prepare(third).payload["items"][0]["mode"] == "full"


def test_other_branch_does_not_inherit_old_branch_provided_marker(tmp_path):
    harness = Harness(tmp_path)
    _, first = active_selection(harness)
    prepared = harness.prepare(first)
    harness.commit(prepared.as_update(harness.state), "prepared-1")
    harness.commit({"branch_control": {"branch_id": "branch-b"}, "rag_context": {}}, "new-branch")
    _, choice = active_selection(harness, suffix="2")
    assert harness.prepare(choice).payload["items"][0]["mode"] == "full"


@pytest.mark.parametrize("budget", [1024, 8192])
def test_long_record_first_page_is_bounded_and_continuations_reproduce_original(tmp_path, budget):
    harness = Harness(tmp_path)
    batch, choice = active_selection(harness, Client(card(Action="核对本地字段。" * 2000)))
    prepared = harness.prepare(choice, max_bytes=budget)
    text = json.dumps(prepared.payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert len(text.encode("utf-8")) <= budget
    item = prepared.payload["items"][0]
    assert item["mode"] == "page"
    data = item["page"]["data"]
    chunks, cursor = [data["text"]], data.get("next_cursor")
    while cursor:
        page, _ = render_page(harness.store.archives, "fixture", _reference(item["reference"]), cursor)
        assert page["ok"]
        chunks.append(page["data"]["text"])
        cursor = page["data"].get("next_cursor")
    original = harness.store.read_candidate(thread_id="fixture", batch_event_id=batch.event_id, key="K1")
    assert "".join(chunks) == json.dumps(original, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def test_multiple_choices_fit_budget_with_explicit_deferred_references(tmp_path):
    harness = Harness(tmp_path)
    hits = [card(id=f"sample.{index}", identity_hash=str(index) * 64, Action="核对字段。" * 1500) for index in range(5)]
    _, choice = active_selection(harness, Client(*hits), keys=["K1", "K2", "K3", "K4", "K5"])
    prepared = harness.prepare(choice, max_bytes=1024)
    assert set(item["key"] for item in prepared.payload["items"]) | set(prepared.payload["deferred"]) == set(choice.keys)
    assert len(json.dumps(prepared.payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()) <= 1024
    assert len(prepared.provided_versions) < 5


def test_prepared_event_reused_after_window_commit_failure_without_false_seen_marker(tmp_path, monkeypatch):
    harness = Harness(tmp_path)
    _, choice = active_selection(harness)
    prepared = harness.prepare(choice)
    source = harness.checkpoint.event_id
    original = harness.checkpoints.save

    def fail(**arguments):
        raise OSError("synthetic checkpoint interruption")

    monkeypatch.setattr(harness.checkpoints, "save", fail)
    with pytest.raises(OSError):
        harness.commit(prepared.as_update(harness.state), "prepared-1")
    assert harness.checkpoint.event_id == source and harness.state["rag_control"] == {}
    reopened = Harness(tmp_path)
    replay = reopened.prepare(choice)
    assert replay.event_id == prepared.event_id and replay.payload == prepared.payload
    reopened.commit(replay.as_update(reopened.state), "prepared-1")
    assert reopened.state["rag_control"]["provided_versions"] == list(prepared.provided_versions)
    assert sum(message.id == "rag-material:" + prepared.event_id for message in reopened.state["messages"]) == 1
    assert reopened.prepare(choice).payload == prepared.payload
    monkeypatch.setattr(harness.checkpoints, "save", original)


def test_prepared_publish_failure_can_rebuild_without_requery(tmp_path, monkeypatch):
    harness = Harness(tmp_path)
    client = Client()
    _, choice = active_selection(harness, client)
    original = harness.events.append

    def fail(**arguments):
        if arguments["event_type"] == EventType.RAG_PREPARED:
            raise OSError("synthetic prepared publish failure")
        return original(**arguments)

    monkeypatch.setattr(harness.events, "append", fail)
    with pytest.raises(OSError):
        harness.prepare(choice)
    assert harness.state["rag_control"] == {}
    reopened = Harness(tmp_path)
    assert reopened.prepare(choice).payload["items"][0]["mode"] == "full" and len(client.calls) == 1


def test_damaged_archive_is_not_replaced_by_a_fresh_query(tmp_path, monkeypatch):
    harness = Harness(tmp_path)
    batch = harness.query()
    original = harness.events.blob_store.get_text
    archived = harness.events.get_event(batch.candidates[0]["reference"]["archive_event_id"])
    body_ref = harness.events.load_content(archived)["entries"][0]["body_ref"]

    def missing(reference):
        if reference == body_ref:
            raise FileNotFoundError("synthetic missing record")
        return original(reference)

    monkeypatch.setattr(harness.events.blob_store, "get_text", missing)
    client = Client()
    with pytest.raises(ValueError, match="unavailable"):
        harness.query(client)
    assert client.calls == []


def test_legacy_state_absent_rag_fields_still_projects_and_loads(tmp_path):
    harness = Harness(tmp_path)
    old_state = {key: value for key, value in harness.checkpoint.state.items()
                 if key not in ("rag_context", "rag_control")}
    source = harness.checkpoints.save(thread_id="legacy", checkpoint_key="initial", state=old_state,
                                      next_node="fixture", context_ref=harness.checkpoint.context_ref)
    store = RagKnowledgeStore(harness.events)
    batch = store.query_once(thread_id="legacy", request_key="legacy-request", checkpoint_event_id=source.event_id,
                             client=Client())
    projected = StateProjector().apply(state_before=old_state, update=batch.as_update())
    assert projected["rag_context"]["batch_event_id"] == batch.event_id
    assert "rag_control" not in old_state and harness.checkpoints.load_latest(thread_id="legacy").schema_version == 2


@pytest.mark.parametrize("phase", ["event", "checkpoint"])
def test_selection_publish_and_state_interruptions_recover_idempotently(tmp_path, monkeypatch, phase):
    harness = Harness(tmp_path)
    batch = harness.query()
    harness.commit(batch.as_update(), "batch")
    original = harness.events.append

    def fail_event(**arguments):
        if arguments["event_type"] == EventType.RAG_SELECTION:
            raise OSError("synthetic selection publish failure")
        return original(**arguments)

    def fail_checkpoint(**arguments):
        raise OSError("synthetic selection checkpoint failure")

    if phase == "event":
        monkeypatch.setattr(harness.events, "append", fail_event)
        with pytest.raises(OSError):
            harness.select(batch, ["K1"])
    else:
        selection = harness.select(batch, ["K1"])
        monkeypatch.setattr(harness.checkpoints, "save", fail_checkpoint)
        with pytest.raises(OSError):
            harness.commit(selection.as_update(), "choice")
    reopened = Harness(tmp_path)
    replay = reopened.select(batch, ["K1"])
    reopened.commit(replay.as_update(), "choice")
    assert reopened.state["rag_context"]["selection_event_id"] == replay.event_id
    assert sum(event.event_type == EventType.RAG_SELECTION for event in reopened.events.iter_events("fixture")) == 1


@pytest.mark.parametrize("after_commit", [False, True])
def test_batch_checkpoint_failure_does_not_repeat_query(tmp_path, monkeypatch, after_commit):
    harness = Harness(tmp_path)
    source = harness.checkpoint.event_id
    client = Client()
    batch = harness.query(client)
    save = harness.checkpoints.save

    def interrupted(**arguments):
        if after_commit:
            save(**arguments)
        raise OSError("synthetic batch checkpoint interruption")

    monkeypatch.setattr(harness.checkpoints, "save", interrupted)
    with pytest.raises(OSError):
        harness.commit(batch.as_update(), "batch")
    reopened = Harness(tmp_path)
    replay_client = Client(error=AssertionError("recorded query must be reused"))
    replay = reopened.store.query_once(thread_id="fixture", request_key="request-1", checkpoint_event_id=source,
                                        client=replay_client)
    assert replay.event_id == batch.event_id and replay_client.calls == [] and len(client.calls) == 1
    if not after_commit:
        reopened.commit(replay.as_update(), "batch")
    assert reopened.state["rag_context"]["batch_event_id"] == batch.event_id


def test_stale_checkpoint_cannot_publish_new_selection_or_preparation(tmp_path):
    harness = Harness(tmp_path)
    batch = harness.query()
    harness.commit(batch.as_update(), "batch")
    source = harness.checkpoint.event_id
    choice = harness.select(batch, ["K1"])
    harness.commit(choice.as_update(), "choice")
    selection_source = harness.checkpoint.event_id
    harness.commit({}, "later")
    with pytest.raises(ValueError, match="latest committed"):
        harness.store.record_selection(thread_id="fixture", checkpoint_event_id=source,
                                        batch_event_id=batch.event_id, selection_key="stale-choice", keys=["K1"])
    with pytest.raises(ValueError, match="latest committed"):
        harness.store.prepare_selected(thread_id="fixture", checkpoint_event_id=selection_source,
                                        selection_event_id=choice.event_id)


def test_invalid_injected_result_cannot_publish_a_batch(tmp_path):
    harness = Harness(tmp_path)
    client = Client(result=RagQueryResult("ready", hits=({"Situation": "synthetic invalid record"},)))
    with pytest.raises(ValueError, match="invalid result"):
        harness.query(client)
    assert harness.query(Client()).status == "unknown" and len(client.calls) == 1


def test_prepared_update_keeps_unrelated_control_and_does_not_mutate_input(tmp_path):
    harness = Harness(tmp_path)
    _, choice = active_selection(harness)
    state = harness.state
    state["rag_control"]["future_counter"] = 2
    original = deepcopy(state)
    prepared = harness.prepare(choice)
    update = prepared.as_update(state)
    assert update["rag_control"]["future_counter"] == 2 and state == original
    state["branch_control"]["branch_id"] = "different-branch"
    with pytest.raises(ValueError, match="active selection"):
        prepared.as_update(state)


@pytest.mark.parametrize("budget", [0, True, 1023, 8193])
def test_invalid_preparation_budget_does_not_publish(tmp_path, budget):
    harness = Harness(tmp_path)
    _, choice = active_selection(harness)
    with pytest.raises(ValueError, match="budget"):
        harness.prepare(choice, max_bytes=budget)
    assert not any(event.event_type == EventType.RAG_PREPARED for event in harness.events.iter_events("fixture"))


@pytest.mark.parametrize("arguments", [{"limit": float("nan")}, {"category": object()}])
def test_non_json_request_binding_is_rejected_before_start(tmp_path, arguments):
    harness = Harness(tmp_path)
    client = Client()
    with pytest.raises((ValueError, TypeError)):
        harness.query(client, **arguments)
    assert client.calls == []
    assert not any(event.event_type == EventType.RAG_QUERY_STARTED for event in harness.events.iter_events("fixture"))
