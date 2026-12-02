import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, message_to_dict
from langgraph.graph import END, StateGraph

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.execution import compile_from_entry, resume_thread
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import State, make_initial_state
from web_agent.runtime.state_projector import StateProjector


def runtime(tmp_path):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    archives = _HistoryArchiveStore(events)
    codec = _HistoryMessageCodec(events)
    recorder = EventRecorder(events)
    snapshots = ContextSnapshotStore(events.blob_store)
    checkpoints = CheckpointStore(events)
    persistence = NodePersistence(
        event_bridge=NodeOutputRecorder(recorder), state_projector=StateProjector(),
        checkpoint_store=checkpoints, context_snapshots=snapshots,
    )
    loader = RecoveryLoader(checkpoints, MessageRebuilder(events), snapshots)
    return events, archives, codec, recorder, snapshots, checkpoints, persistence, loader


def archive(archives, key, text, sources=()):
    message = AIMessage(id=key, content=text, additional_kwargs={"process_notes": ["original"]})
    for source in sources:
        message = source.as_source(message)
    event = archives.archive(
        thread_id="task", archive_key=key, keep_recent=1,
        messages=[
            SystemMessage(id="archive-system", content="fixed"),
            HumanMessage(id="archive-task", content="task"),
            message, AIMessage(id="archive-tail", content="unrelated recent detail"),
        ],
    )
    recall = archives.read(thread_id="task", archive_event_id=event.event_id, message_id=key)
    return event, recall


def graph_of_sources(archives):
    deep_event, deep = archive(archives, "deep", "DEEP_BODY_NOT_EXPANDED")
    first_event, first = archive(archives, "first", "FIRST_DIRECT_BODY", [deep])
    second_event, second = archive(archives, "second", "SECOND_DIRECT_BODY")
    primary_event, primary = archive(archives, "primary", "PRIMARY_BODY\nunchanged", [first, second])
    return (deep_event, first_event, second_event, primary_event), (deep, first, second, primary)


def wrapper(recall, message_id="current-result"):
    return recall.as_reference(ToolMessage(
        id=message_id, tool_call_id="current-call", name="read_history",
        content="arbitrary temporary display", artifact={"temporary": "not persisted"},
    ))


def test_history_group_paginates_only_reply_and_tool_results(tmp_path):
    _, archives, codec, _, snapshots, *_ = runtime(tmp_path)
    reasoning = "思路\t" * 2600
    tool_output = "证据\r\n" * 4000
    assistant = AIMessage(
        id="assistant", content="plan", additional_kwargs={"reasoning_content": reasoning},
        tool_calls=[{"id": "a", "name": "first", "args": {}},
                    {"id": "b", "name": "second", "args": {}}],
    )
    event = archives.archive(
        thread_id="task", archive_key="group", keep_recent=1,
        messages=[SystemMessage(id="s", content="system"), HumanMessage(id="h", content="task"),
                  assistant,
                  ToolMessage(id="tb", tool_call_id="b", content="second result"),
                  ToolMessage(id="ta", tool_call_id="a", content=tool_output),
                  AIMessage(id="recent", content="unrelated")],
    )
    ref = _HistoryReference(event.event_id, "assistant")
    first = codec.prepare_page(thread_id="task", reference=ref, cursor=None, tool_call_id="read")
    stored = snapshots.save(messages=[first.model_copy(update={"id": "page"})],
                            thread_id="task", history_codec=codec)
    restored = snapshots.load(content_ref=stored, thread_id="task", history_codec=codec)[0]
    assert restored.content == first.content
    assert snapshots.load_with_refs(content_ref=stored)[0][0].content == ""

    pages = []
    cursor = None
    for _ in range(30):
        result = codec.prepare_page(thread_id="task", reference=ref, cursor=cursor, tool_call_id="read")
        assert result.status == "success"
        assert len(result.content.encode("utf-8")) <= 8192
        data = json.loads(result.content)["data"]
        pages.append(data)
        cursor = data.get("next_cursor")
        if cursor is None:
            break
    assert cursor is None
    assert list(dict.fromkeys(page["section"] for page in pages)) == [
        "reply", "tool_output",
    ]
    assert pages[0]["text"] == "plan" and reasoning not in json.dumps(pages)
    assert "".join(page["text"] for page in pages if page["reference"]["message_id"] == "ta") == tool_output
    assert pages[-1]["text"] == "second result"

    target = _HistoryReference(event.event_id, "ta")
    direct = codec.prepare_page(thread_id="task", reference=target, cursor=None, tool_call_id="direct")
    assert json.loads(direct.content)["data"]["section"] == "tool_output"
    invalid = codec.prepare_page(thread_id="task", reference=target, cursor="0:9999999", tool_call_id="bad")
    assert json.loads(invalid.content)["error_kind"] == "invalid_cursor"


def test_saved_legacy_reasoning_page_is_filtered_on_restore(tmp_path):
    events, archives, codec, _, _, *_ = runtime(tmp_path)
    _, original = archive(archives, "reply", "visible reply")
    reference = original.reference.to_dict()
    raw = json.dumps({"ok": True, "tool": "read_history", "error": "", "data": {
        "reference": reference, "section": "reasoning", "text": "old-private-sentinel",
        "next_cursor": "1:0",
    }})
    page_ref, _ = events.blob_store.put_text(raw)
    legacy = ToolMessage(name="read_history", tool_call_id="old", content="", additional_kwargs={
        "history_reference": reference,
        "history_view": {"version": 2, "thread_id": "task", "reference": reference,
                         "cursor": None, "page_ref": page_ref},
    })
    restored = codec.prepare(thread_id="task", message=legacy)
    assert json.loads(restored.content)["data"]["restart_from_first_page"]
    assert "old-private-sentinel" not in restored.content
    fresh = codec.prepare_page(thread_id="task", reference=original.reference, cursor=None, tool_call_id="new")
    assert json.loads(fresh.content)["data"]["text"] == "visible reply"


def body_ref(events, event):
    return events.load_content(event)["entries"][0]["body_ref"]


def block_refs(monkeypatch, events, refs):
    blocked = set(refs)
    original = events.blob_store.get_text

    def read(ref):
        if ref in blocked:
            raise FileNotFoundError("test content unavailable")
        return original(ref)

    monkeypatch.setattr(events.blob_store, "get_text", read)
    return blocked


def matching_files(events, marker):
    return {
        path.relative_to(events.blob_store.root)
        for path in events.blob_store.root.rglob("*")
        if path.is_file() and marker in path.read_text(encoding="utf-8")
    }


def test_primary_and_direct_sources_are_separate_and_deeper_sources_are_not_expanded(tmp_path):
    events, archives, codec, *_ = runtime(tmp_path)
    _, recalls = graph_of_sources(archives)
    raw = wrapper(recalls[-1])
    before = message_to_dict(raw)

    prepared = codec.prepare(thread_id="task", message=raw)
    view = json.loads(prepared.content)

    assert view["主体消息"]["原文"]["data"]["content"] == "PRIMARY_BODY\nunchanged"
    assert [item["原文"]["data"]["content"] for item in view["关联资料"]] == [
        "FIRST_DIRECT_BODY", "SECOND_DIRECT_BODY"
    ]
    assert view["关联资料"][0]["未展开引用"] == [recalls[0].reference.to_dict()]
    assert "DEEP_BODY_NOT_EXPANDED" not in prepared.content
    assert view["缺失项"] == []
    assert prepared.id == "current-result"
    assert prepared.tool_call_id == "current-call"
    assert prepared.name == "read_history"
    assert message_to_dict(raw) == before


def test_duplicate_direct_sources_are_deduplicated_without_changing_order(tmp_path):
    _, archives, codec, *_ = runtime(tmp_path)
    _, direct = archive(archives, "direct", "direct detail")
    _, primary = archive(archives, "primary", "primary detail", [direct, direct])
    prepared = codec.prepare(thread_id="task", message=wrapper(primary))
    assert len(json.loads(prepared.content)["关联资料"]) == 1


@pytest.mark.parametrize("failure", [FileNotFoundError, OSError])
def test_missing_direct_material_does_not_block_primary_or_other_material(
    tmp_path, monkeypatch, failure
):
    events, archives, codec, *_ = runtime(tmp_path)
    archive_events, recalls = graph_of_sources(archives)
    blocked = body_ref(events, archive_events[2])
    original = events.blob_store.get_text

    def read(ref):
        if ref == blocked:
            raise failure("variable operating-system error text")
        return original(ref)

    monkeypatch.setattr(events.blob_store, "get_text", read)
    prepared = codec.prepare(thread_id="task", message=wrapper(recalls[-1]))
    view = json.loads(prepared.content)
    assert view["主体消息"]["原文"]["data"]["content"] == "PRIMARY_BODY\nunchanged"
    assert [item["标识"] for item in view["关联资料"]] == ["R1"]
    assert view["缺失项"][0]["标识"] == "R2"
    assert view["缺失项"][0]["引用"] == recalls[2].reference.to_dict()
    assert "variable operating-system" not in prepared.content


def test_missing_primary_yields_placeholder_and_available_direct_materials(tmp_path, monkeypatch):
    events, archives, codec, *_ = runtime(tmp_path)
    archive_events, recalls = graph_of_sources(archives)
    block_refs(monkeypatch, events, [body_ref(events, archive_events[-1])])

    view = json.loads(codec.prepare(thread_id="task", message=wrapper(recalls[-1])).content)

    assert view["主体消息"]["原文"] is None
    assert [item["标识"] for item in view["缺失项"]] == ["主体"]
    assert len(view["关联资料"]) == 2


def test_unknown_primary_returns_a_reference_placeholder(tmp_path):
    _, _, codec, *_ = runtime(tmp_path)
    message = HumanMessage(id="missing", content="must not be mistaken for original", additional_kwargs={
        "history_reference": {"archive_event_id": "missing-event", "message_id": "missing-message"}
    })
    result = codec.prepare(thread_id="task", message=message)
    view = json.loads(result.content)
    assert view["主体消息"]["原文"] is None
    assert view["缺失项"][0]["引用"]["message_id"] == "missing-message"
    assert "must not be mistaken" not in result.content


def test_unrelated_message_blob_does_not_block_primary(tmp_path, monkeypatch):
    events, archives, codec, *_ = runtime(tmp_path)
    event, recalled = archive(archives, "primary", "PRIMARY_BODY")
    source_ref = events.load_content(event)["source_context_ref"]
    refs = json.loads(events.blob_store.get_text(source_ref))["message_refs"]
    block_refs(monkeypatch, events, [refs[-1], refs[0]])

    prepared = codec.prepare(thread_id="task", message=wrapper(recalled))

    assert json.loads(prepared.content)["主体消息"]["原文"]["data"]["content"] == "PRIMARY_BODY"


def test_missing_source_manifest_still_allows_the_recorded_body_version(tmp_path, monkeypatch):
    events, archives, codec, *_ = runtime(tmp_path)
    event, recalled = archive(archives, "primary", "PRIMARY_BODY")
    block_refs(monkeypatch, events, [events.load_content(event)["source_context_ref"]])
    result = codec.prepare(thread_id="task", message=wrapper(recalled))
    assert json.loads(result.content)["主体消息"]["原文"]["data"]["content"] == "PRIMARY_BODY"


def test_generated_missing_view_is_fixed_and_new_recall_can_try_again(tmp_path, monkeypatch):
    events, archives, codec, *_ = runtime(tmp_path)
    archive_events, recalls = graph_of_sources(archives)
    blocked = block_refs(monkeypatch, events, [body_ref(events, archive_events[2])])
    first = codec.prepare(thread_id="task", message=wrapper(recalls[-1], "first-call-result"))
    frozen = first.content
    blocked.clear()

    assert codec.prepare(thread_id="task", message=first).content == frozen
    stored = codec.to_storage(thread_id="task", message=first)
    restored = _HistoryMessageCodec(events).prepare(thread_id="task", message=stored)
    assert restored.content == frozen
    second = codec.prepare(thread_id="task", message=wrapper(recalls[-1], "second-call-result"))
    assert json.loads(second.content)["缺失项"] == []
    assert first.content == frozen


def test_available_in_memory_view_is_not_refetched_when_storage_later_changes(tmp_path, monkeypatch):
    events, archives, codec, *_ = runtime(tmp_path)
    event, recalled = archive(archives, "primary", "PRIMARY_BODY")
    prepared = codec.prepare(thread_id="task", message=wrapper(recalled))
    block_refs(monkeypatch, events, [body_ref(events, event)])

    assert codec.prepare(thread_id="task", message=prepared).content == prepared.content
    stored = codec.to_storage(thread_id="task", message=prepared)
    recovered = _HistoryMessageCodec(events).prepare(thread_id="task", message=stored)
    assert json.loads(recovered.content)["主体消息"]["原文"] is None
    assert recovered.additional_kwargs["history_view"]["primary"]["status"] == "missing"


def test_event_and_snapshot_paths_store_only_references_and_restore_same_view(tmp_path):
    events, archives, codec, recorder, snapshots, *_ = runtime(tmp_path)
    _, recalls = graph_of_sources(archives)
    markers = ["PRIMARY_BODY", "FIRST_DIRECT_BODY", "SECOND_DIRECT_BODY"]
    before = {marker: matching_files(events, marker) for marker in markers}
    prepared = recorder.prepare_message(thread_id="task", message=wrapper(recalls[-1]))

    records = recorder.record_message(thread_id="task", message=prepared)
    context_ref = snapshots.save(
        messages=[prepared], thread_id="task", history_codec=codec
    )

    for marker in markers:
        assert matching_files(events, marker) == before[marker]
        assert all(marker not in event.preview for event in events.iter_events("task"))
    semantic = events.load_content(records[0])
    assert set(semantic) == {"history_reference", "history_view"}
    snapshot = events.load_content(records[-1])
    assert snapshot["data"]["content"] == ""
    assert snapshot["data"]["artifact"] is None
    restored = snapshots.load(
        content_ref=context_ref, thread_id="task", history_codec=_HistoryMessageCodec(events)
    )[0]
    assert message_to_dict(restored) == message_to_dict(prepared)
    history = MessageRebuilder(events).load_messages(thread_id="task")
    assert message_to_dict(history[-1]) == message_to_dict(prepared)


@pytest.mark.parametrize("message_type", [SystemMessage, HumanMessage, AIMessage])
def test_all_semantic_message_roles_use_reference_payloads(tmp_path, message_type):
    events, archives, _, recorder, *_ = runtime(tmp_path)
    _, recalled = archive(archives, "primary", "PRIMARY_BODY")
    message = recalled.as_reference(message_type(id="current", content="temporary display"))
    records = recorder.record_message(thread_id="task", message=message)
    assert "history_reference" in events.load_content(records[0])
    assert events.load_content(records[-1])["data"]["content"] == ""


def test_new_analysis_keeps_full_content_sources_and_process_fields(tmp_path):
    events, archives, _, recorder, snapshots, *_ = runtime(tmp_path)
    _, recalled = archive(archives, "primary", "PRIMARY_BODY")
    analysis = recalled.as_source(AIMessage(
        id="new-analysis", content="new process detail\n" * 1000,
        additional_kwargs={"process_notes": ["one", "two"]},
    ))
    records = recorder.record_message(thread_id="task", message=analysis)
    ref = snapshots.save(messages=[analysis], thread_id="task", history_codec=recorder.history_codec)
    assert events.load_content(records[0]) == analysis.content
    assert message_to_dict(snapshots.load(content_ref=ref)[0]) == message_to_dict(analysis)
    assert "history_view" not in analysis.additional_kwargs


def test_expanded_snapshot_without_codec_is_rejected_before_writing(tmp_path):
    events, archives, *_ = runtime(tmp_path)
    _, recalled = archive(archives, "primary", "PRIMARY_BODY")
    before = {path for path in events.blob_store.root.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="requires a message codec"):
        ContextSnapshotStore(events.blob_store).save(messages=[wrapper(recalled)])
    assert {path for path in events.blob_store.root.rglob("*") if path.is_file()} == before


def test_append_only_writer_without_resolver_cannot_store_expanded_history(tmp_path):
    _, archives, *_ = runtime(tmp_path)
    _, recalled = archive(archives, "primary", "PRIMARY_BODY")

    class Writer:
        def append(self, **kwargs):
            raise AssertionError("must reject before writing")

    with pytest.raises(ValueError, match="requires a message codec"):
        EventRecorder(Writer()).record_message(thread_id="task", message=wrapper(recalled))


@pytest.mark.parametrize("changed", ["version", "thread", "reference", "hash", "status"])
def test_invalid_view_descriptor_is_not_silently_reinterpreted(tmp_path, changed):
    _, archives, codec, *_ = runtime(tmp_path)
    _, recalled = archive(archives, "primary", "PRIMARY_BODY")
    prepared = codec.prepare(thread_id="task", message=wrapper(recalled))
    descriptor = prepared.additional_kwargs["history_view"]
    if changed == "version":
        descriptor["version"] = 2
    elif changed == "thread":
        descriptor["thread_id"] = "other-task"
    elif changed == "reference":
        descriptor["primary"]["reference"]["message_id"] = "another-message"
    elif changed == "hash":
        descriptor["render_hash"] = "bad"
    else:
        descriptor["primary"]["status"] = "unknown"
    with pytest.raises(ValueError):
        codec.to_storage(thread_id="task", message=prepared)


def test_invalid_canonical_version_returns_missing_without_changing_task_identity(tmp_path):
    events, archives, codec, *_ = runtime(tmp_path)
    event, recalled = archive(archives, "primary", "PRIMARY_BODY")
    payload = events.load_content(event)
    payload["entries"][0]["body_ref"] = "sha256:" + "0" * 64
    invalid = events.append(thread_id="task", event_type=EventType.MESSAGE_ARCHIVE, content=payload)
    message = ToolMessage(id="current", tool_call_id="current-call", content="", additional_kwargs={
        "history_reference": {"archive_event_id": invalid.event_id, "message_id": "primary"}
    })
    view = codec.prepare(thread_id="task", message=message)
    assert view.id == "current"
    assert view.tool_call_id == "current-call"
    assert json.loads(view.content)["缺失项"][0]["原因"] == "引用或原文格式不一致"


def test_manual_stop_resumes_after_reference_node_without_repeating_it(tmp_path):
    events, archives, _, recorder, snapshots, checkpoints, persistence, _ = runtime(tmp_path)
    _, recalls = graph_of_sources(archives)
    primary = recalls[-1]
    calls = []
    state = make_initial_state(
        target="local-task", goal="finish task",
        messages=[
            SystemMessage(id="current-system", content="fixed instructions"),
            HumanMessage(id="current-task", content="task information"),
            AIMessage(id="query-request", content="", tool_calls=[{
                "id": "current-call", "name": "read_history", "args": {}, "type": "tool_call"
            }]),
        ],
    )
    for message in state["messages"]:
        recorder.record_message(thread_id="task", message=message)

    def graph(persistence, *, entry_node, stop=False):
        def read_node(state):
            calls.append("read")
            return {"messages": [wrapper(primary)]}

        def finish(state):
            calls.append("finish")
            assert json.loads(state["messages"][-1].content)["主体消息"]["原文"] is not None
            if stop:
                raise KeyboardInterrupt()
            return {"success": True}

        builder = StateGraph(State)
        builder.add_node("read", wrap_function_node(
            node_name="read", node=read_node, persistence=persistence,
            next_node_resolver=fixed_next_node("finish"),
        ))
        builder.add_node("finish", wrap_function_node(
            node_name="finish", node=finish, persistence=persistence,
            next_node_resolver=fixed_next_node(None),
        ))
        builder.add_edge("read", "finish")
        builder.add_edge("finish", END)
        return compile_from_entry(builder, entry_node=entry_node)

    with pytest.raises(KeyboardInterrupt):
        graph(persistence, entry_node="read", stop=True).invoke(
            state, config={"configurable": {"thread_id": "task"}}
        )
    saved = checkpoints.load_latest(thread_id="task")
    raw = snapshots.load(content_ref=saved.context_ref)[-1]
    assert raw.content == ""
    frozen_descriptor = deepcopy(raw.additional_kwargs["history_view"])

    _, _, _, _, _, _, reopened_persistence, loader = runtime(tmp_path)
    recovered = loader.load_latest(thread_id="task", include_history=True)
    before = recovered.to_state()["messages"][-1]
    assert before.id == "current-result"
    assert before.tool_call_id == "current-call"
    result = resume_thread(
        thread_id="task", loader=loader,
        graph_factory=lambda node: graph(reopened_persistence, entry_node=node),
    )
    assert calls == ["read", "finish", "finish"]
    assert result["success"] is True
    assert result["messages"][-1].content == before.content
    assert result["messages"][-1].additional_kwargs["history_view"] == frozen_descriptor
    assert recovered.message_history[-1].content == before.content


def test_missing_subject_reference_can_still_commit_and_recover(tmp_path):
    events, _, _, _, _, checkpoints, persistence, loader = runtime(tmp_path)
    state = make_initial_state(target="local-task", goal="finish", messages=[])
    message = HumanMessage(id="missing", content="", additional_kwargs={
        "history_reference": {"archive_event_id": "missing", "message_id": "old"}
    })
    update = persistence.commit(
        thread_id="task", node_name="step", state_before=state,
        update={"messages": [message]}, next_node_resolver=fixed_next_node("finish"),
    )
    assert json.loads(update["messages"][0].content)["主体消息"]["原文"] is None
    restored = loader.load_latest(thread_id="task").to_state()["messages"][0]
    assert restored.content == update["messages"][0].content
    assert checkpoints.load_latest(thread_id="task").next_node == "finish"
