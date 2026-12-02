"""Synthetic pages, isolated persistence and injected models; no external I/O."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_to_dict

from web_agent.storage.history import codec as codec_module
from web_agent.context import compression as compression_module
from web_agent.context.compression import _ContextCompressor
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference, _reference
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.events import EventType
from web_agent.runtime.execution import resume_thread
from web_agent.storage.history.knowledge_references import is_rag_reference
from web_agent.rag.runtime import RagPolicy, RagRuntime
from web_agent.runtime.rollback.runtime import replacement_update
from web_agent.tests.support.context_compression import Model as SummaryModel
from web_agent.tests.support.context_compression import summary
from web_agent.tests.support.rag_client import card
from web_agent.tests.support.rag_graph import CONFIG
from web_agent.tests.support.rag_graph import Model
from web_agent.tests.support.rag_graph import call
from web_agent.tests.support.rag_graph import factory
from web_agent.tests.support.rag_store import Client
from web_agent.tests.support.rag_store import Harness
from web_agent.tests.support.rag_store import active_selection


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("RAG recovery checks must remain offline")
    monkeypatch.setattr("socket.create_connection", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)
    monkeypatch.setattr("socket.getaddrinfo", unexpected)


def damage(events, reference, mode="missing"):
    blobs = events.blob_store
    path = blobs._digest_path(blobs._parse_reference(reference)).resolve()
    assert path.is_relative_to(blobs.root.resolve())
    if mode == "missing":
        path.unlink()
    else:
        path.write_bytes(b"synthetic damaged cache")


def fixture_page(tmp_path):
    h = Harness(tmp_path, thread="t")
    client = Client(card(Action="READ_PAGE_MARKER_5A4" + "r" * 7000 + "UNREAD_TAIL_5A4" + "u" * 7000))
    batch = h.query(client)
    h.commit(batch.as_update(), "batch")
    reference = _reference(batch.candidates[0]["reference"])
    codec = _HistoryMessageCodec(h.events)
    page = codec.prepare_page(thread_id="t", reference=reference, cursor=None, tool_call_id="read-1")
    page.id = "read-page-1"
    assert "READ_PAGE_MARKER_5A4" in page.content and "UNREAD_TAIL_5A4" not in page.content
    request = AIMessage(id="read-request-1", content="Read the first page", tool_calls=[
        call("read_history", "read-1", reference.to_dict())])
    rag = RagRuntime(h.events, client, RagPolicy())
    control = rag.remember_pages(h.state, "t", [page])
    control["quota"] = {"round": h.state["tier"], "query": [], "knowledge": ["read-1"],
                        "history": [], "history_base": 0}
    control["provided_versions"] = [batch.candidates[0]["snapshot_hash"]]
    h.commit({"messages": [request, page], "rag_control": control}, "read")
    archive = h.events.get_event(reference.archive_event_id)
    body_ref = h.events.load_content(archive)["entries"][0]["body_ref"]
    return h, client, reference, page, body_ref


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_saved_rag_page_reconstructed_exactly_after_reopen_without_query_or_charge(tmp_path, mode):
    h, client, _, page, _ = fixture_page(tmp_path)
    control = deepcopy(h.state["rag_control"])
    event_count = len(list(h.events.iter_events("t")))
    page_ref = page.additional_kwargs["history_view"]["page_ref"]
    damage(h.events, page_ref, mode)
    reopened = Harness(tmp_path, thread="t")
    actual = reopened.state["messages"][-1]
    assert actual.content == page.content and actual.status == "success"
    assert reopened.events.blob_store.get_text(page_ref) == page.content
    assert reopened.state["rag_control"] == control and len(client.calls) == 1
    assert len(list(reopened.events.iter_events("t"))) == event_count


@pytest.mark.parametrize("cache_missing", [False, True])
def test_missing_original_never_substitutes_newer_record_or_requeries(tmp_path, cache_missing):
    h, client, reference, page, body_ref = fixture_page(tmp_path)
    newer = h.query(Client(card(Action="NEWER_VERSION_MUST_NOT_APPEAR")), key="newer")
    assert newer.candidates[0]["reference"] != reference.to_dict()
    damage(h.events, body_ref)
    if cache_missing:
        damage(h.events, page.additional_kwargs["history_view"]["page_ref"])
    reopened = Harness(tmp_path, thread="t")
    actual = reopened.state["messages"][-1]
    if cache_missing:
        assert actual.status == "error" and json.loads(actual.content)["error_kind"] == "history_unavailable"
    else:
        assert actual.content == page.content and actual.status == "success"
    assert "NEWER_VERSION_MUST_NOT_APPEAR" not in actual.content and len(client.calls) == 1
    rag = RagRuntime(reopened.events, client, RagPolicy())
    assert rag.kind("t", call("read_history", "missing", reference.to_dict())) == "knowledge"


def test_page_rebuild_rejects_changed_bytes_even_if_source_remains_readable(tmp_path, monkeypatch):
    h, _, _, page, _ = fixture_page(tmp_path)
    page_ref = page.additional_kwargs["history_view"]["page_ref"]
    damage(h.events, page_ref)
    original = codec_module.render_page

    def altered(*args, **kwargs):
        payload, anchor = original(*args, **kwargs)
        payload["data"]["text"] += "DIFFERENT_RENDER_VERSION"
        return payload, anchor

    monkeypatch.setattr(codec_module, "render_page", altered)
    actual = Harness(tmp_path, thread="t").state["messages"][-1]
    assert actual.status == "error" and "DIFFERENT_RENDER_VERSION" not in actual.content
    with pytest.raises(FileNotFoundError):
        h.events.blob_store.get_text(page_ref)


def test_cache_repair_write_failure_propagates_without_checkpoint_or_charge(tmp_path, monkeypatch):
    h, client, _, page, _ = fixture_page(tmp_path)
    checkpoint = h.checkpoint.event_id
    damage(h.events, page.additional_kwargs["history_view"]["page_ref"])

    def fail(*args, **kwargs):
        raise OSError("synthetic cache write failure")

    monkeypatch.setattr(type(h.events.blob_store), "restore_verified_text", fail)
    with pytest.raises(OSError, match="synthetic cache write failure"):
        Harness(tmp_path, thread="t").state
    assert h.checkpoint.event_id == checkpoint and len(client.calls) == 1


def test_verified_blob_restore_rejects_wrong_identity_and_keeps_existing_bytes(tmp_path):
    h = Harness(tmp_path)
    reference, _ = h.events.blob_store.put_text("saved bytes")
    with pytest.raises(ValueError, match="identity"):
        h.events.blob_store.restore_verified_text(reference, "different bytes")
    assert h.events.blob_store.get_text(reference) == "saved bytes"


def test_ordinary_page_cache_failure_keeps_original_unavailable_behavior(tmp_path):
    h = Harness(tmp_path, thread="t")
    archive = _HistoryArchiveStore(h.events).archive(thread_id="t", archive_key="ordinary", keep_recent=0,
        messages=[*h.state["messages"][:2], HumanMessage(id="ordinary", content="ORDINARY_BODY")])
    reference = _HistoryReference(archive.event_id, "ordinary")
    codec = _HistoryMessageCodec(h.events)
    page = codec.prepare_page(thread_id="t", reference=reference, cursor=None, tool_call_id="ordinary")
    stub = codec.to_storage(thread_id="t", message=page)
    damage(h.events, page.additional_kwargs["history_view"]["page_ref"])
    actual = _HistoryMessageCodec(h.events).prepare(thread_id="t", message=stub)
    assert actual.status == "error" and "ORDINARY_BODY" not in actual.content
    assert not is_rag_reference(h.events, "t", reference)


def test_cross_thread_descriptor_cannot_use_valid_page_cache_or_memory(tmp_path):
    h, client, reference, page, _ = fixture_page(tmp_path)
    assert not is_rag_reference(h.events, "another-thread", reference)
    assert RagRuntime(h.events, client, RagPolicy()).kind("another-thread", call("read_history", "x", reference.to_dict())) == "history"
    forged = deepcopy(page)
    forged.additional_kwargs["history_view"]["thread_id"] = "another-thread"
    with pytest.raises(ValueError, match="different task"):
        _HistoryMessageCodec(h.events).prepare(thread_id="another-thread", message=forged)


@pytest.mark.parametrize("cursor", ["1:0", "v2:0:0", "v3:9:0", "v3:0:99999999"])
def test_obsolete_or_invalid_cursor_charges_knowledge_only_and_preserves_progress(tmp_path, cursor):
    h, _, reference, page, _ = fixture_page(tmp_path)
    progress = h.state["rag_control"]["read_pages"]
    h.commit({"messages": [AIMessage(id="bad-cursor-request", content="Read page", tool_calls=[
        call("read_history", "bad-cursor", {**reference.to_dict(), "cursor": cursor})])]}, "bad-request")
    client = Client(error=AssertionError("must not query"))
    with pytest.raises(KeyboardInterrupt):
        factory(h.persistence, Model([KeyboardInterrupt()]), client)("analyze_tool").invoke(h.state, CONFIG)
    restored = Harness(tmp_path, thread="t").state
    quota = restored["rag_control"]["quota"]
    assert quota["knowledge"] == ["read-1", "bad-cursor"] and quota["history"] == []
    assert restored["rag_control"]["read_pages"] == progress and client.calls == []
    result = next(m for m in restored["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "bad-cursor")
    assert json.loads(result.content)["error_kind"] == "invalid_cursor"


def test_missing_body_read_through_graph_still_uses_knowledge_quota(tmp_path):
    h, _, reference, page, body_ref = fixture_page(tmp_path)
    damage(h.events, body_ref)
    following = json.loads(page.content)["data"]["next_cursor"]
    h.commit({"messages": [AIMessage(id="missing-source-request", content="Read next page", tool_calls=[
        call("read_history", "missing-source", {**reference.to_dict(), "cursor": following})])]}, "missing-request")
    client = Client(error=AssertionError("must not query"))
    with pytest.raises(KeyboardInterrupt):
        factory(h.persistence, Model([KeyboardInterrupt()]), client)("analyze_tool").invoke(h.state, CONFIG)
    state = Harness(tmp_path, thread="t").state
    assert state["rag_control"]["quota"]["knowledge"] == ["read-1", "missing-source"]
    assert state["rag_control"]["quota"]["history"] == [] and state["round_progress"]["history_calls"] == 0
    result = next(m for m in state["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "missing-source")
    assert result.status == "error" and client.calls == []


def legacy_wrapper(h, reference):
    primary = HumanMessage(id="old-page-subject", content="READ_PAGE_MARKER_5A4",
        additional_kwargs={"history_sources": [reference.to_dict()]})
    archive = _HistoryArchiveStore(h.events).archive(thread_id="t", archive_key="legacy-page", keep_recent=0,
        messages=[*h.state["messages"][:2], primary])
    ref = _HistoryReference(archive.event_id, primary.id)
    return HumanMessage(id="old-page-wrapper", content="", additional_kwargs={"history_reference": ref.to_dict()})


@pytest.mark.parametrize("legacy_descriptor", [False, True])
def test_legacy_related_rag_body_stays_reference_only_after_restore_and_save(tmp_path, legacy_descriptor):
    h, _, reference, _, _ = fixture_page(tmp_path)
    wrapper = legacy_wrapper(h, reference)
    codec = _HistoryMessageCodec(h.events)
    if legacy_descriptor:
        old_content = "READ_PAGE_MARKER_5A4 UNREAD_TAIL_5A4"
        wrapper.content = old_content
        wrapper.additional_kwargs["history_view"] = {
            "version": 1, "thread_id": "t",
            "primary": {"reference": wrapper.additional_kwargs["history_reference"], "status": "available", "reason": None},
            "related": [{"reference": reference.to_dict(), "status": "available", "reason": None, "further_references": []}],
            "render_hash": hashlib.sha256(old_content.encode()).hexdigest(),
        }
    view = codec.prepare(thread_id="t", message=wrapper)
    assert "READ_PAGE_MARKER_5A4" in view.content and "UNREAD_TAIL_5A4" not in view.content
    assert json.loads(view.content)["未展开知识引用"] == [reference.to_dict()]
    stub = codec.to_storage(thread_id="t", message=view)
    assert stub.content == "" and stub.additional_kwargs["rag_reference_only"] == [reference.to_dict()]
    restored = _HistoryMessageCodec(h.events).prepare(thread_id="t", message=stub)
    assert restored.content == view.content
    h.commit({"messages": [restored]}, "legacy-view")
    assert Harness(tmp_path, thread="t").state["messages"][-1].content == view.content


def test_known_card_classification_survives_manifest_loss_and_does_not_trust_prefix(tmp_path):
    h, client, reference, _, _ = fixture_page(tmp_path)
    damage(h.events, h.events.get_event(reference.archive_event_id).content_ref)
    rag = RagRuntime(h.events, client, RagPolicy())
    assert rag.kind("t", call("read_history", "missing-index", reference.to_dict())) == "knowledge"
    invented = {"archive_event_id": "unknown-archive", "message_id": "rag-card:" + "a" * 64}
    assert rag.kind("t", call("read_history", "invented", invented)) == "history"


def test_read_page_survives_normal_then_emergency_compression_with_continuation(tmp_path):
    h, client, reference, page, _ = fixture_page(tmp_path)
    candidate = HumanMessage(id="unselected-candidate", content="CANDIDATE_NOT_FOR_SUMMARY_5A4",
                            additional_kwargs={"rag_kind": "candidate"})
    h.commit({"messages": [candidate, AIMessage(id="recent", content="Recent neutral observation")]}, "tail")
    normal = SummaryModel(AIMessage(content=summary("READ_PAGE_MARKER_5A4 retained")))
    result = _ContextCompressor(h.events, normal).prepare(thread_id="t", state=h.state, keep_recent=1)
    assert result.status == "ready"
    h.commit(result.as_update(h.state), "normal-compression")
    seen = str([m.content for request in normal.calls for m in request])
    assert "READ_PAGE_MARKER_5A4" in seen
    assert "UNREAD_TAIL_5A4" not in seen and "CANDIDATE_NOT_FOR_SUMMARY_5A4" not in seen
    reopened = Harness(tmp_path, thread="t")
    emergency = SummaryModel(AIMessage(content=summary("READ_PAGE_MARKER_5A4 retained again")))
    prepared = _ContextCompressor(reopened.events, emergency).prepare(
        thread_id="t", state=reopened.state, keep_recent=0, emergency=True)
    assert prepared.status == "ready"
    reopened.commit(prepared.as_update(reopened.state), "emergency-compression")
    seen = str([m.content for request in emergency.calls for m in request])
    assert "READ_PAGE_MARKER_5A4" in seen and "UNREAD_TAIL_5A4" not in seen
    restored = Harness(tmp_path, thread="t")
    rag = RagRuntime(restored.events, client, RagPolicy())
    continuation = rag.continuations(restored.state)
    assert continuation == [{"reference": reference.to_dict(), "next_cursor": json.loads(page.content)["data"]["next_cursor"]}]
    assert restored.state["rag_control"]["quota"]["knowledge"] == ["read-1"]

    def inspect_request(messages, names):
        body = str([m.content for m in messages])
        assert "已读知识的继续读取入口" in body and continuation[0]["next_cursor"] in body
        assert "UNREAD_TAIL_5A4" not in body
        return AIMessage(content="Continue the saved page", tool_calls=[call("read_history", "read-2", {
            **reference.to_dict(), "cursor": continuation[0]["next_cursor"]})])

    def inspect_following(messages, names):
        assert "UNREAD_TAIL_5A4" in str([m.content for m in messages])
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        factory(restored.persistence, Model([inspect_request, inspect_following]), client)("analyze").invoke(restored.state, CONFIG)
    state = Harness(tmp_path, thread="t").state
    assert state["rag_control"]["quota"]["knowledge"] == ["read-1", "read-2"]
    assert state["rag_control"]["quota"]["history"] == []
    assert len(client.calls) == 1


def test_completed_page_result_reused_after_checkpoint_failure_and_cache_loss(tmp_path, monkeypatch):
    h, client, reference, page, _ = fixture_page(tmp_path)
    cursor = json.loads(page.content)["data"]["next_cursor"]
    h.commit({"messages": [AIMessage(id="read-request-2", content="Continue page", tool_calls=[
        call("read_history", "read-2", {**reference.to_dict(), "cursor": cursor})])]}, "next-page")
    model = Model([KeyboardInterrupt()])
    save = CheckpointStore.save

    def interrupted(self, *args, **kwargs):
        if kwargs["checkpoint_key"].startswith("node:analyze_tool:"):
            raise OSError("synthetic page checkpoint interruption")
        return save(self, *args, **kwargs)

    monkeypatch.setattr(CheckpointStore, "save", interrupted)
    with pytest.raises(OSError, match="page checkpoint"):
        factory(h.persistence, model, client)("analyze_tool").invoke(h.state, CONFIG)
    reserved = h.state
    assert reserved["rag_control"]["quota"]["knowledge"] == ["read-1", "read-2"]
    result_event = h.events.get_by_dedupe_key(thread_id="t", dedupe_key="tool-result:read-2")
    assert result_event is not None
    saved = h.events.load_content(result_event)
    damage(h.events, saved["history_view"]["page_ref"])
    monkeypatch.setattr(CheckpointStore, "save", save)
    reopened = Harness(tmp_path, thread="t")
    with pytest.raises(KeyboardInterrupt):
        resume_thread(thread_id="t", loader=reopened.loader, graph_factory=factory(reopened.persistence, model, client))
    restored = Harness(tmp_path, thread="t").state
    assert restored["rag_control"]["quota"]["knowledge"] == ["read-1", "read-2"]
    assert restored["rag_control"]["read_pages"][-1]["cursor"] == cursor
    assert sum(isinstance(m, ToolMessage) and m.tool_call_id == "read-2" for m in restored["messages"]) == 1
    assert sum(e.event_type == EventType.TOOL_RESULT and e.metadata.get("tool_call_id") == "read-2"
               for e in h.events.iter_events("t")) == 1
    assert len(client.calls) == 1


def test_alias_reference_with_missing_body_is_still_knowledge(tmp_path):
    h, client, reference, page, body_ref = fixture_page(tmp_path)
    subject = HumanMessage(id="knowledge-alias", content="", additional_kwargs={"history_reference": reference.to_dict()})
    event = _HistoryArchiveStore(h.events).archive(thread_id="t", archive_key="alias", keep_recent=0,
        messages=[*h.state["messages"][:2], subject])
    alias = _HistoryReference(event.event_id, subject.id)
    damage(h.events, body_ref)
    assert is_rag_reference(h.events, "t", alias)
    assert RagRuntime(h.events, client, RagPolicy()).kind("t", call("read_history", "alias", alias.to_dict())) == "knowledge"


def test_automatically_prepared_first_page_keeps_continuation_without_manual_charge(tmp_path):
    h = Harness(tmp_path, thread="t")
    client = Client(card(Action="AUTO_READ_MARKER_5A4" + "a" * 7000 + "AUTO_UNREAD_TAIL_5A4" + "b" * 7000))
    batch, _ = active_selection(h, client)
    rag = RagRuntime(h.events, client, RagPolicy())
    update = rag.prepare(h.state, "t", h.checkpoint.event_id)
    h.commit(update, "automatic-material")
    content = json.loads(update["messages"][0].content)
    following = content["items"][0]["page"]["data"]["next_cursor"]
    assert "AUTO_READ_MARKER_5A4" in update["messages"][0].content
    assert "AUTO_UNREAD_TAIL_5A4" not in update["messages"][0].content
    model = SummaryModel()
    prepared = _ContextCompressor(h.events, model).prepare(thread_id="t", state=h.state, keep_recent=0)
    assert prepared.status == "ready"
    assert "AUTO_UNREAD_TAIL_5A4" not in str([m.content for request in model.calls for m in request])
    h.commit(prepared.as_update(h.state), "compress-auto-material")
    state = Harness(tmp_path, thread="t").state
    assert rag.continuations(state) == [{"reference": batch.candidates[0]["reference"], "next_cursor": following}]
    assert "quota" not in state["rag_control"] and len(client.calls) == 1


def test_older_reference_projection_summary_is_not_reused(tmp_path, monkeypatch):
    h, _, _, _, _ = fixture_page(tmp_path)
    state = h.state

    def older_fingerprint(value, keep_recent, emergency=False):
        payload = {"version": 2, "keep_recent": keep_recent, "emergency": emergency,
                   "messages": [message_to_dict(m) for m in value["messages"]],
                   "summary": value.get("summary", ""), "summary_ref": value.get("summary_ref"),
                   "epoch": value.get("epoch", 0)}
        return hashlib.sha256(compression_module._json(payload).encode("utf-8")).hexdigest()

    with monkeypatch.context() as patch:
        patch.setattr(compression_module, "_fingerprint", older_fingerprint)
        old = _ContextCompressor(h.events, SummaryModel()).prepare(thread_id="t", state=state, keep_recent=0)
        assert old.status == "ready"
    with pytest.raises(ValueError, match="window version"):
        old.as_update(state)
    new_model = SummaryModel(AIMessage(content=summary("NEW_REFERENCE_PROJECTION_5A4")))
    result = _ContextCompressor(h.events, new_model).prepare(thread_id="t", state=state, keep_recent=0)
    assert result.status == "ready" and "NEW_REFERENCE_PROJECTION_5A4" in result.summary
    assert len(new_model.calls) == 1 and result.input_digest != old.input_digest


def test_prepared_summary_reused_after_checkpoint_failure_with_rebuilt_page(tmp_path, monkeypatch):
    h, client, _, page, _ = fixture_page(tmp_path)
    before = h.state
    model = SummaryModel()
    result = _ContextCompressor(h.events, model).prepare(thread_id="t", state=before, keep_recent=0)
    assert result.status == "ready"
    save = CheckpointStore.save

    def fail(*args, **kwargs):
        raise OSError("synthetic checkpoint failure")

    monkeypatch.setattr(CheckpointStore, "save", fail)
    with pytest.raises(OSError):
        h.commit(result.as_update(before), "compression-retry")
    monkeypatch.setattr(CheckpointStore, "save", save)
    damage(h.events, page.additional_kwargs["history_view"]["page_ref"])
    reopened = Harness(tmp_path, thread="t")
    unavailable = SummaryModel(error=AssertionError("must reuse saved summary"))
    replay = _ContextCompressor(reopened.events, unavailable).prepare(thread_id="t", state=reopened.state, keep_recent=0)
    assert replay == result and unavailable.calls == []
    reopened.commit(replay.as_update(reopened.state), "compression-retry")
    assert Harness(tmp_path, thread="t").state["epoch"] == 1 and len(model.calls) == 1 and len(client.calls) == 1


@pytest.mark.parametrize("failure", ["before_commit", "after_commit"])
def test_branch_switch_failure_reopens_consistent_page_window_and_quota(tmp_path, monkeypatch, failure):
    h, client, _, page, _ = fixture_page(tmp_path)
    control = {**h.state["branch_control"], "rollback_count": 0, "preparation": {
        "key": "synthetic-switch", "branch_id": "branch-a", "snapshot_event_id": "synthetic-snapshot"}}
    h.commit({"branch_control": control}, "switch-ready")
    before = h.state
    quota = deepcopy(before["rag_control"]["quota"])
    prepared = SimpleNamespace(messages=[*before["messages"][:2],
        HumanMessage(id="candidate-handoff:synthetic-switch", content='{"closed_branches":[]}')])
    update = replacement_update(before, prepared)
    save = CheckpointStore.save

    def interrupted(self, *args, **kwargs):
        if failure == "after_commit":
            save(self, *args, **kwargs)
        raise OSError("synthetic branch switch interruption")

    monkeypatch.setattr(CheckpointStore, "save", interrupted)
    with pytest.raises(OSError):
        h.commit(update, "switch")
    monkeypatch.setattr(CheckpointStore, "save", save)
    damage(h.events, page.additional_kwargs["history_view"]["page_ref"])
    reopened = Harness(tmp_path, thread="t")
    state = reopened.state
    if failure == "before_commit":
        assert state["branch_control"]["branch_id"] == "branch-a"
        assert state["messages"][-1].content == page.content
        reopened.commit(replacement_update(state, prepared), "switch")
    state = Harness(tmp_path, thread="t").state
    assert state["branch_control"]["rollback_count"] == 1 and state["branch_control"]["branch_id"] != "branch-a"
    assert state["rag_context"] == {} and state["rag_control"] == {"quota": quota}
    assert "READ_PAGE_MARKER_5A4" not in str([m.content for m in state["messages"]])
    assert RagRuntime(h.events, client, RagPolicy()).continuations(state) == [] and len(client.calls) == 1
