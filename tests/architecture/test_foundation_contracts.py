"""Architecture gates and offline contracts for the extracted foundation."""
import ast
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.domain.history import _HistoryReference, _reference
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.models.budget import ApiBudget
from web_agent.models.budget import ApiBudgetExceeded
from web_agent.models.gateway import ModelGateway
from web_agent.observability.model_calls import call_records
from web_agent.shared.input_budget import count_for_window, estimate_input
from web_agent.shared.json_bounds import bounded_rows, clip_text, json_bytes
from web_agent.tests.support.dependency_graph import cycles, dependency_graph, production_sources


from web_agent.tests.support.layout import ROOT, source_paths


def test_production_import_graph_is_acyclic_including_local_and_type_imports():
    assert cycles(dependency_graph(ROOT)) == []


def test_foundation_has_no_dependency_on_runtime_or_tool_implementations():
    graph = dependency_graph(ROOT)
    for module, targets in graph.items():
        if module.startswith(("web_agent.shared.", "web_agent.domain.")):
            assert all(target.startswith(("web_agent.shared", "web_agent.domain")) for target in targets), (module, targets)


def test_moved_symbols_are_imported_from_their_new_owners():
    retired = {
        "web_agent.context": {"KEEP", "_MessagePartition", "_plan_message_partition", "_validate_tool_pairs"},
        "web_agent.context_runtime": {"InputCount", "estimate_input", "_estimate_serialized_input", "count_for_window"},
        "web_agent._history_archive": {"_HistoryReference", "_AvailableHistory", "_HistoryRecall", "_reference", "_reference_stub", "_sources"},
        "web_agent.tools.result": {"json_bytes", "clip_text", "bounded_rows"},
    }
    for path in [*production_sources(ROOT), *source_paths(ROOT)]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "web_agent.message_privacy", path
                assert not ({alias.name for alias in node.names} & retired.get(node.module, set())), path


@pytest.mark.parametrize("value", ["中性记录" * 20, '"\\\n\t' * 30, "🙂" * 50])
def test_json_bounds_account_for_unicode_and_escaping(value):
    clipped = clip_text(value, 32)
    assert json_bytes(clipped) <= 32
    assert value.startswith(clipped)
    rows = [{"item": value}, {"item": "second"}]
    limit = json_bytes([rows[0]])
    assert bounded_rows(rows, limit) == rows[:1]
    assert json_bytes(bounded_rows(rows, limit)) <= limit


def test_injected_counter_and_fallback_preserve_complete_input():
    messages = [HumanMessage(content="SYNTHETIC_INPUT_" * 40)]
    before = messages[0].content
    counted = count_for_window(messages, counter=lambda value: 100)
    assert (counted.tokens, counted.guard_tokens, counted.method) == (100, 230, "deepseek-v41-text")

    def unavailable(value):
        raise ValueError("synthetic counter failure")

    fallback = count_for_window(messages, extra={"fixture": True}, counter=unavailable)
    assert fallback.tokens == estimate_input(messages, extra={"fixture": True})
    assert fallback.guard_tokens == fallback.tokens
    assert (fallback.method, fallback.fallback_reason) == ("utf8-bytes", "ValueError")
    assert messages[0].content == before


def test_snapshot_uses_structural_codec_without_importing_its_implementation(tmp_path):
    class Codec:
        def __init__(self):
            self.calls = []

        def to_storage(self, *, thread_id, message):
            self.calls.append(("store", thread_id))
            return message.model_copy(update={"content": "SYNTHETIC_STORED"})

        def prepare(self, *, thread_id, message):
            self.calls.append(("prepare", thread_id))
            return message.model_copy(update={"content": "SYNTHETIC_PREPARED"})

    codec = Codec()
    snapshots = ContextSnapshotStore(BlobStore(tmp_path / "blobs"))
    message = HumanMessage(id="fixture", content="SYNTHETIC_ORIGINAL")
    ref = snapshots.save(messages=[message], thread_id="fixture-thread", history_codec=codec)
    assert snapshots.load(content_ref=ref)[0].content == "SYNTHETIC_STORED"
    assert snapshots.load(content_ref=ref, thread_id="fixture-thread", history_codec=codec)[0].content == "SYNTHETIC_PREPARED"
    assert message.content == "SYNTHETIC_ORIGINAL"
    assert codec.calls == [("store", "fixture-thread"), ("prepare", "fixture-thread")]
    assert _reference({"archive_event_id": "fixture-archive", "message_id": "fixture"}) == _HistoryReference("fixture-archive", "fixture")


@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt])
def test_model_recorder_retains_request_filtering_and_exception_contract(tmp_path, failure):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    messages = [SystemMessage(content="fixture system"), HumanMessage(content="fixture request")]
    response = AIMessage(content="fixture response", additional_kwargs={"reasoning_content": "SYNTHETIC_PRIVATE_MARKER"})

    def invoke():
        if failure:
            raise failure("synthetic failure")
        return response

    kwargs = dict(call=invoke, messages=messages, thread_id="fixture", role="primary", stage="fixture", epoch=0)
    if failure:
        with pytest.raises(failure):
            ModelGateway(events).invoke(**kwargs)
    else:
        assert ModelGateway(events).invoke(**kwargs) is response
    row, = call_records(events, "fixture")
    assert row["estimated_input"] == estimate_input(messages)
    assert row["result"]["status"] == ("cancelled" if failure is KeyboardInterrupt else "failed" if failure else "succeeded")
    request = json.loads(events.blob_store.get_text(row["request_ref"]))
    assert len(request["message_refs"]) == 2
    if failure is None:
        assert "SYNTHETIC_PRIVATE_MARKER" not in events.blob_store.get_text(row["result"]["response_ref"])


def test_unpublished_model_result_remains_unknown_and_retains_budget_after_reopen(tmp_path, monkeypatch):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    append = events.append

    def fail_finish(**kwargs):
        if kwargs["event_type"] == EventType.MODEL_CALL_FINISHED:
            raise OSError("synthetic publication failure")
        return append(**kwargs)

    monkeypatch.setattr(events, "append", fail_finish)
    with pytest.raises(OSError):
        ModelGateway(events).invoke(call=lambda: AIMessage(content="fixture response"),
            messages=[HumanMessage(content="fixture request")], thread_id="fixture", role="primary",
            stage="fixture", epoch=0, model_name="deepseek-flash", max_output=100,
            budget=ApiBudget(events, "fixture", max_calls=1))
    reopened = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    assert call_records(reopened, "fixture")[0]["result"] is None
    with pytest.raises(ApiBudgetExceeded):
        ModelGateway(reopened).invoke(call=lambda: pytest.fail("unknown result was replayed"),
            messages=[HumanMessage(content="fixture request")], thread_id="fixture", role="primary",
            stage="fixture", epoch=0, model_name="deepseek-flash", max_output=100,
            budget=ApiBudget(reopened, "fixture", max_calls=1))
