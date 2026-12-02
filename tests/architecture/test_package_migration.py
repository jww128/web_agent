"""Storage layering and recovery of a fixture published by commit 566ca70."""
import ast
import json
from pathlib import Path
import sqlite3

import pytest
from langgraph.graph import END, StateGraph

from web_agent.domain.state import State
from web_agent.observability.events import EventRecorder
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.execution import compile_from_entry, resume_thread
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.runtime.state_projector import StateProjector
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.tests.support.dependency_graph import dependency_graph, import_targets, production_sources


from web_agent.tests.support.layout import ROOT, source_paths


def test_package_migration_is_complete_and_old_imports_are_retired():
    moves = json.loads((ROOT / "tests/support/migration_5b2.json").read_text(encoding="utf-8"))
    retired = {"web_agent." + Path(old).stem for old in moves}
    for old, new in moves.items():
        assert not (ROOT / old).exists(), old
        assert (ROOT / new).is_file(), new
    for path in [*production_sources(ROOT), *source_paths(ROOT)]:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        targets = set(import_targets(ROOT, path, tree))
        # web_agent.context now names the inert package, not the removed context.py.
        assert not ((targets & retired) - {"web_agent.context"}), path
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "web_agent.context":
                assert all((ROOT / "context" / (a.name + ".py")).is_file() for a in node.names), path


def test_storage_depends_only_on_storage_domain_and_shared_modules():
    for module, targets in dependency_graph(ROOT).items():
        if module.startswith("web_agent.storage"):
            assert all(target.startswith(("web_agent.storage", "web_agent.domain", "web_agent.shared"))
                       for target in targets), (module, targets)


def test_new_package_initializers_have_no_executable_initialization():
    for name in ("context", "storage", "storage/history", "rag", "runtime",
                 "runtime/rollback", "runtime/snapshots", "observability"):
        tree = ast.parse((ROOT / name / "__init__.py").read_text(encoding="utf-8"))
        assert all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                   and isinstance(n.value.value, str) for n in tree.body), name


def test_pre_migration_store_keeps_hashes_and_resumes_exactly_once(tmp_path):
    fixture = json.loads((ROOT / "tests/fixtures/5b1_storage.json").read_text(encoding="utf-8"))
    assert fixture["synthetic"] is True and fixture["baseline_commit"] == "566ca70"
    for relative, content in fixture["blobs"].items():
        path = (tmp_path / "blobs" / relative).resolve()
        assert path.is_relative_to((tmp_path / "blobs").resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    with sqlite3.connect(tmp_path / "events.sqlite3") as connection:
        connection.executescript(fixture["database_sql"])

    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    checkpoints, snapshots = CheckpointStore(events), ContextSnapshotStore(events.blob_store)
    loader = RecoveryLoader(checkpoints, MessageRebuilder(events), snapshots)
    view = loader.load_latest(thread_id=fixture["thread_id"])
    state = view.to_state()
    assert view.next_node == "fixture_resume"
    assert [message.id for message in state["messages"]] == fixture["message_ids"]
    assert snapshots.save(messages=state["messages"]) == fixture["context_ref"]
    recalled = _HistoryArchiveStore(events).read(thread_id=fixture["thread_id"],
        archive_event_id=fixture["archive_event_id"], message_id="fixture-old")
    assert recalled.message.content == "SYNTHETIC_ARCHIVED_BODY"
    persistence = NodePersistence(NodeOutputRecorder(EventRecorder(events)), StateProjector(), checkpoints, snapshots)
    calls = []

    def finish(state):
        calls.append(state["target"])
        return {"success": True}

    def factory(entry):
        builder = StateGraph(State)
        builder.add_node("fixture_resume", wrap_function_node(node_name="fixture_resume", node=finish,
            persistence=persistence, next_node_resolver=fixed_next_node(None)))
        builder.add_edge("fixture_resume", END)
        return compile_from_entry(builder, entry_node=entry)

    result = resume_thread(thread_id=fixture["thread_id"], loader=loader, graph_factory=factory)
    assert result["success"] is True and calls == ["synthetic records"]
    event_ids = [event.event_id for event in events.iter_events(fixture["thread_id"])]
    assert resume_thread(thread_id=fixture["thread_id"], loader=loader,
                         graph_factory=lambda entry: pytest.fail("completed fixture rebuilt graph"))["success"]
    assert [event.event_id for event in events.iter_events(fixture["thread_id"])] == event_ids
