import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, message_to_dict

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore, EventType


def runtime(tmp_path):
    events = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    return events, _HistoryArchiveStore(events)


def window(*body):
    return [
        SystemMessage(id="system", content="fixed instructions"),
        HumanMessage(id="task", content="fixed task"),
        *body,
        AIMessage(id="tail", content="recent process"),
    ]


def save_original(archives, *, key="first", text="original detail", message_id="old"):
    return archives.archive(
        thread_id="thread-1",
        archive_key=key,
        messages=window(AIMessage(id=message_id, content=text)),
        keep_recent=1,
    )


def recall_original(archives, event, message_id="old"):
    return archives.read(
        thread_id="thread-1", archive_event_id=event.event_id, message_id=message_id
    )


def body_files(events, marker):
    # 检查整个测试 Blob 目录，确认没有通过另一种消息包装再次保存原文。
    return {
        path.relative_to(events.blob_store.root)
        for path in events.blob_store.root.rglob("*")
        if path.is_file() and marker in path.read_text(encoding="utf-8")
    }


def test_archive_binds_source_versions_and_reads_after_reopen(tmp_path):
    events, archives = runtime(tmp_path)
    original = AIMessage(
        id="old",
        content="full original detail",
        additional_kwargs={"process_notes": ["first", "second"]},
    )
    messages = window(original)
    before = [message_to_dict(message) for message in messages]

    event = archives.archive(
        thread_id="thread-1", archive_key="first", messages=messages, keep_recent=1
    )
    assert event is not None
    assert event.event_type == EventType.MESSAGE_ARCHIVE
    payload = events.load_content(event)
    source = ContextSnapshotStore(events.blob_store).load_with_refs(
        content_ref=payload["source_context_ref"]
    )
    assert payload["entries"][0]["body_ref"] == source[2][1]
    assert payload["prefix_ids"] == ["system", "task"]
    assert payload["recent_ids"] == ["tail"]
    assert [message_to_dict(message) for message, _ in source] == before

    _, reopened = runtime(tmp_path)
    recalled = recall_original(reopened, event)
    assert message_to_dict(recalled.message) == message_to_dict(original)
    assert recalled.reference.to_dict() == {
        "archive_event_id": event.event_id, "message_id": "old"
    }
    assert [message_to_dict(message) for message in messages] == before


def test_repeated_archive_reuses_event_and_blobs(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    before = {path for path in events.blob_store.root.rglob("*") if path.is_file()}

    second = save_original(archives)

    assert first.event_id == second.event_id
    assert list(events.iter_events("thread-1")) == [first]
    assert {path for path in events.blob_store.root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("changed", ["body", "recent", "keep"])
def test_archive_key_cannot_be_reused_for_another_source(tmp_path, changed):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    messages = window(AIMessage(id="old", content="original detail"))
    keep_recent = 1
    if changed == "body":
        messages[2].content = "different original detail"
    elif changed == "recent":
        messages[-1].content = "different recent process"
    else:
        messages.insert(3, AIMessage(id="extra", content="one more process"))
        keep_recent = 2

    with pytest.raises(ValueError, match="dedupe key collision"):
        archives.archive(
            thread_id="thread-1", archive_key="first",
            messages=messages, keep_recent=keep_recent,
        )
    assert list(events.iter_events("thread-1")) == [first]


def test_same_message_id_keeps_both_content_versions(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives, key="v1", text="version one")
    second = save_original(archives, key="v2", text="version two")

    assert recall_original(archives, first).message.content == "version one"
    assert recall_original(archives, second).message.content == "version two"
    first_payload = events.load_content(first)
    second_payload = events.load_content(second)
    assert first_payload["source_context_ref"] != second_payload["source_context_ref"]
    assert first_payload["entries"][0]["body_ref"] != second_payload["entries"][0]["body_ref"]


def test_input_changes_after_archive_do_not_change_saved_version(tmp_path):
    _, archives = runtime(tmp_path)
    message = AIMessage(id="old", content="original", additional_kwargs={"steps": [1]})
    event = archives.archive(
        thread_id="thread-1", archive_key="first", messages=window(message), keep_recent=1
    )
    message.content = "changed"
    message.additional_kwargs["steps"].append(2)
    recalled = recall_original(archives, event)
    recalled.message.content = "changed recalled object"

    original = recall_original(archives, event).message
    assert original.content == "original"
    assert original.additional_kwargs["steps"] == [1]


def test_no_archive_candidates_produces_no_writes(tmp_path, monkeypatch):
    events, archives = runtime(tmp_path)

    def forbidden_write(*args, **kwargs):
        raise AssertionError("empty archive must not write blobs")

    monkeypatch.setattr(events.blob_store, "put_text", forbidden_write)
    assert archives.archive(
        thread_id="thread-1", archive_key="empty", messages=window()
    ) is None
    assert list(events.iter_events("thread-1")) == []


def test_recalled_payload_is_rearchived_without_copying_original(tmp_path):
    events, archives = runtime(tmp_path)
    marker = "UNIQUE_ORIGINAL_BODY_" + "detail" * 1000
    first = save_original(archives, text=marker)
    recalled = recall_original(archives, first)
    wrapper = HumanMessage(
        id="recall-1", content=marker,
        additional_kwargs={"display_copy": marker},
        response_metadata={"debug_copy": marker},
    )
    tagged = recalled.as_reference(wrapper)
    assert tagged.content == marker
    assert "history_reference" not in wrapper.additional_kwargs
    before = body_files(events, marker)
    assert len(before) == 1

    second = archives.archive(
        thread_id="thread-1", archive_key="second", messages=window(tagged), keep_recent=1
    )

    assert body_files(events, marker) == before
    payload = events.load_content(second)
    entry = payload["entries"][0]
    assert entry["kind"] == "reference"
    assert entry["origin"] == recalled.reference.to_dict()
    assert entry["body_ref"] == events.load_content(first)["entries"][0]["body_ref"]
    stub = ContextSnapshotStore(events.blob_store).load(
        content_ref=payload["source_context_ref"]
    )[2]
    assert stub.content == ""
    assert stub.response_metadata == {}
    assert stub.additional_kwargs == {"history_reference": recalled.reference.to_dict()}
    assert archives.read(
        thread_id="thread-1", archive_event_id=second.event_id, message_id="recall-1"
    ).message.content == marker


def test_reference_in_recent_region_also_persists_without_body_copy(tmp_path):
    events, archives = runtime(tmp_path)
    marker = "UNIQUE_RECENT_REFERENCE_" + "detail" * 1000
    first = save_original(archives, text=marker)
    tagged = recall_original(archives, first).as_reference(
        HumanMessage(id="recent-reference", content=marker)
    )
    before = body_files(events, marker)

    second = archives.archive(
        thread_id="thread-1", archive_key="second",
        messages=window(AIMessage(id="new-process", content="new process"), tagged),
        keep_recent=2,
    )

    payload = events.load_content(second)
    assert payload["recent_ids"] == ["recent-reference", "tail"]
    assert [entry["message_id"] for entry in payload["entries"]] == ["new-process"]
    saved = ContextSnapshotStore(events.blob_store).load(
        content_ref=payload["source_context_ref"]
    )
    assert saved[3].content == ""
    assert tagged.content == marker
    assert body_files(events, marker) == before


def test_reformatted_reference_payload_does_not_change_archive_identity(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    recalled = recall_original(archives, first)
    first_wrapper = recalled.as_reference(HumanMessage(id="alias", content="display one"))
    second_wrapper = recalled.as_reference(HumanMessage(
        id="alias", content="display two", response_metadata={"display": "different"}
    ))
    second = archives.archive(
        thread_id="thread-1", archive_key="alias",
        messages=window(first_wrapper), keep_recent=1,
    )
    repeated = archives.archive(
        thread_id="thread-1", archive_key="alias",
        messages=window(second_wrapper), keep_recent=1,
    )
    assert second.event_id == repeated.event_id
    assert len(list(events.iter_events("thread-1"))) == 2


def test_tool_reference_keeps_current_call_link_but_not_artifact_copy(tmp_path):
    events, archives = runtime(tmp_path)
    marker = "UNIQUE_TOOL_BODY_" + "detail" * 1000
    request = AIMessage(id="request", content="", tool_calls=[{
        "id": "original-call", "name": "local_task", "args": {}, "type": "tool_call"
    }])
    result = ToolMessage(
        id="result", tool_call_id="original-call", content=marker,
        artifact={"original": marker},
    )
    first = archives.archive(
        thread_id="thread-1", archive_key="first", messages=window(request, result), keep_recent=1
    )
    recalled = recall_original(archives, first, "result")
    new_request = AIMessage(id="new-request", content="", tool_calls=[{
        "id": "new-call", "name": "read_history", "args": {}, "type": "tool_call"
    }])
    materialized = recalled.as_reference(ToolMessage(
        id="new-result", tool_call_id="new-call", content=marker,
        artifact={"another_copy": marker},
    ))
    before = body_files(events, marker)

    second = archives.archive(
        thread_id="thread-1", archive_key="second",
        messages=window(new_request, materialized), keep_recent=1,
    )

    assert body_files(events, marker) == before
    source = ContextSnapshotStore(events.blob_store).load(
        content_ref=events.load_content(second)["source_context_ref"]
    )
    assert source[3].tool_call_id == "new-call"
    assert source[3].content == ""
    assert source[3].artifact is None
    original = archives.read(
        thread_id="thread-1", archive_event_id=second.event_id, message_id="new-result"
    ).message
    assert isinstance(original, ToolMessage)
    assert original.tool_call_id == "original-call"
    assert original.artifact == {"original": marker}


def test_new_analysis_keeps_full_content_and_sources(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    recalled = recall_original(archives, first)
    analysis = AIMessage(
        id="analysis", content="new analysis\n" * 1000,
        additional_kwargs={"process_notes": ["one", "two"]},
    )
    tagged = recalled.as_source(analysis)
    second = archives.archive(
        thread_id="thread-1", archive_key="analysis", messages=window(tagged), keep_recent=1
    )

    entry = events.load_content(second)["entries"][0]
    assert entry["kind"] == "original"
    assert entry["sources"] == [recalled.reference.to_dict()]
    restored = recall_original(archives, second, "analysis").message
    assert restored.content == analysis.content
    assert restored.additional_kwargs["process_notes"] == ["one", "two"]
    assert restored.additional_kwargs["history_sources"] == [recalled.reference.to_dict()]
    assert "history_sources" not in analysis.additional_kwargs
    assert "history_reference" not in restored.additional_kwargs


def test_source_tagging_deduplicates_the_same_source(tmp_path):
    _, archives = runtime(tmp_path)
    recalled = recall_original(archives, save_original(archives))
    first = recalled.as_source(AIMessage(id="analysis", content="new process"))
    second = recalled.as_source(first)
    assert second.additional_kwargs["history_sources"] == [recalled.reference.to_dict()]
    assert first is not second


def test_reference_aliases_are_flattened_to_original(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    recalled = recall_original(archives, first)
    second = archives.archive(
        thread_id="thread-1", archive_key="second",
        messages=window(recalled.as_reference(HumanMessage(id="alias-1", content="display"))),
        keep_recent=1,
    )
    from_alias = recall_original(archives, second, "alias-1")
    assert from_alias.reference == recalled.reference

    # 即使调用方给出中间别名，写入时也要规范化到原始版本。
    third = archives.archive(
        thread_id="thread-1", archive_key="third",
        messages=window(HumanMessage(id="alias-2", content="another display", additional_kwargs={
            "history_reference": {"archive_event_id": second.event_id, "message_id": "alias-1"}
        })), keep_recent=1,
    )
    assert events.load_content(third)["entries"][0]["origin"] == recalled.reference.to_dict()
    assert recall_original(archives, third, "alias-2").reference == recalled.reference


def test_analysis_sources_are_normalized_from_aliases(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    recalled = recall_original(archives, first)
    second = archives.archive(
        thread_id="thread-1", archive_key="alias",
        messages=window(recalled.as_reference(HumanMessage(id="alias", content="display"))),
        keep_recent=1,
    )
    analysis = AIMessage(id="analysis", content="new analysis", additional_kwargs={
        "history_sources": [
            {"archive_event_id": second.event_id, "message_id": "alias"},
            recalled.reference.to_dict(),
        ]
    })
    event = archives.archive(
        thread_id="thread-1", archive_key="analysis", messages=window(analysis), keep_recent=1
    )
    assert events.load_content(event)["entries"][0]["sources"] == [recalled.reference.to_dict()]
    assert len(analysis.additional_kwargs["history_sources"]) == 2


@pytest.mark.parametrize("operation", ["reference-to-source", "source-to-reference"])
def test_reference_and_analysis_markers_cannot_be_confused(tmp_path, operation):
    _, archives = runtime(tmp_path)
    recalled = recall_original(archives, save_original(archives))
    message = AIMessage(id="new", content="new content")
    with pytest.raises(ValueError):
        if operation == "reference-to-source":
            recalled.as_source(recalled.as_reference(message))
        else:
            recalled.as_reference(recalled.as_source(message))


@pytest.mark.parametrize("metadata", [
    {"history_reference": None},
    {"history_reference": "not a reference"},
    {"history_reference": {"archive_event_id": "a"}},
    {"history_reference": {"archive_event_id": "", "message_id": "m"}},
    {"history_sources": "not a list"},
    {"history_sources": ["not a reference"]},
])
def test_invalid_history_metadata_is_rejected_before_writes(tmp_path, metadata):
    events, archives = runtime(tmp_path)
    with pytest.raises(ValueError):
        archives.archive(
            thread_id="thread-1", archive_key="bad",
            messages=window(AIMessage(id="bad", content="original", additional_kwargs=metadata)),
            keep_recent=1,
        )
    assert list(events.iter_events("thread-1")) == []
    assert not any(path.is_file() for path in events.blob_store.root.rglob("*"))


def test_mixed_markers_are_rejected_without_saving_body(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    reference = recall_original(archives, first).reference.to_dict()
    with pytest.raises(ValueError, match="also declare sources"):
        archives.archive(
            thread_id="thread-1", archive_key="mixed",
            messages=window(AIMessage(id="mixed", content="new process", additional_kwargs={
                "history_reference": reference, "history_sources": [reference],
            })), keep_recent=1,
        )
    assert list(events.iter_events("thread-1")) == [first]


def test_missing_reference_and_retained_message_are_not_readable(tmp_path):
    _, archives = runtime(tmp_path)
    first = save_original(archives)
    with pytest.raises(LookupError, match="does not exist"):
        archives.read(thread_id="thread-1", archive_event_id="missing", message_id="old")
    with pytest.raises(LookupError, match="not in the archive"):
        recall_original(archives, first, "tail")


def test_other_thread_cannot_read_or_reuse_the_archive(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    with pytest.raises(ValueError, match="different thread"):
        archives.read(thread_id="thread-2", archive_event_id=first.event_id, message_id="old")
    payload = recall_original(archives, first).as_reference(
        HumanMessage(id="alias", content="display")
    )
    with pytest.raises(ValueError, match="different thread"):
        archives.archive(
            thread_id="thread-2", archive_key="bad", messages=window(payload), keep_recent=1
        )
    assert list(events.iter_events("thread-2")) == []


def test_non_archive_event_cannot_be_used_as_reference(tmp_path):
    events, archives = runtime(tmp_path)
    event = events.append(
        thread_id="thread-1", event_type=EventType.STATE_CHANGE, content={}
    )
    with pytest.raises(ValueError, match="not a message archive"):
        recall_original(archives, event)


@pytest.mark.parametrize("changed", ["schema", "partition", "entries", "body-version"])
def test_invalid_archive_record_is_not_silently_accepted(tmp_path, changed):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    payload = events.load_content(first)
    if changed == "schema":
        payload["schema_version"] = 2
    elif changed == "partition":
        payload["recent_ids"] = []
    elif changed == "entries":
        payload["entries"] = "bad"
    else:
        payload["entries"][0]["body_ref"] = "sha256:" + "0" * 64
    invalid = events.append(
        thread_id="thread-1", event_type=EventType.MESSAGE_ARCHIVE, content=payload
    )
    with pytest.raises(ValueError):
        recall_original(archives, invalid)


@pytest.mark.parametrize("changed", ["body-version", "embedded-body"])
def test_reference_record_cannot_point_to_wrong_version_or_embed_body(tmp_path, changed):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    recalled = recall_original(archives, first)
    alias = archives.archive(
        thread_id="thread-1", archive_key="alias",
        messages=window(recalled.as_reference(HumanMessage(id="alias", content="display"))),
        keep_recent=1,
    )
    payload = events.load_content(alias)
    if changed == "body-version":
        payload["entries"][0]["body_ref"] = "sha256:" + "0" * 64
    else:
        payload["entries"][0]["content"] = "must not be embedded"
    invalid = events.append(
        thread_id="thread-1", event_type=EventType.MESSAGE_ARCHIVE, content=payload
    )
    with pytest.raises(ValueError):
        recall_original(archives, invalid, "alias")


def test_persisted_reference_chain_is_rejected(tmp_path):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    alias = archives.archive(
        thread_id="thread-1", archive_key="alias",
        messages=window(recall_original(archives, first).as_reference(
            HumanMessage(id="alias", content="display")
        )), keep_recent=1,
    )
    indirect = {"archive_event_id": alias.event_id, "message_id": "alias"}
    source_ref = ContextSnapshotStore(events.blob_store).save(messages=window(
        HumanMessage(id="bad-alias", content="", additional_kwargs={"history_reference": indirect})
    ))
    invalid = events.append(
        thread_id="thread-1", event_type=EventType.MESSAGE_ARCHIVE,
        content={
            "schema_version": 1, "source_context_ref": source_ref, "keep_recent": 1,
            "prefix_ids": ["system", "task"], "recent_ids": ["tail"],
            "entries": [{
                "message_id": "bad-alias", "kind": "reference", "origin": indirect,
                "body_ref": events.load_content(first)["entries"][0]["body_ref"],
            }],
        },
    )
    with pytest.raises(ValueError, match="directly to an original"):
        recall_original(archives, invalid, "bad-alias")


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_unavailable_source_does_not_fall_back_to_another_version(tmp_path, monkeypatch, mode):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    body_ref = events.load_content(first)["entries"][0]["body_ref"]
    original_get = events.blob_store.get_text

    def unavailable(ref):
        if ref == body_ref:
            if mode == "missing":
                raise FileNotFoundError("source missing")
            raise OSError("source integrity check failed")
        return original_get(ref)

    monkeypatch.setattr(events.blob_store, "get_text", unavailable)
    with pytest.raises(OSError):
        recall_original(archives, first)


def test_failed_publish_does_not_change_existing_records_or_input(tmp_path, monkeypatch):
    events, archives = runtime(tmp_path)
    first = save_original(archives)
    messages = window(AIMessage(id="new", content="new content"))
    before = [message_to_dict(message) for message in messages]

    def fail_publish(**kwargs):
        raise OSError("publish failed")

    monkeypatch.setattr(events, "append", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        archives.archive(
            thread_id="thread-1", archive_key="new", messages=messages, keep_recent=1
        )
    assert list(events.iter_events("thread-1")) == [first]
    assert [message_to_dict(message) for message in messages] == before


def test_fixed_prefix_cannot_be_replaced_by_a_reference(tmp_path):
    _, archives = runtime(tmp_path)
    first = save_original(archives)
    messages = window(AIMessage(id="another", content="new process"))
    messages[0] = recall_original(archives, first).as_reference(messages[0])
    with pytest.raises(ValueError, match="fixed prefix"):
        archives.archive(
            thread_id="thread-1", archive_key="bad", messages=messages, keep_recent=1
        )


def test_reference_payload_cannot_drop_new_calls(tmp_path):
    _, archives = runtime(tmp_path)
    first = save_original(archives)
    request = AIMessage(id="request", content="", tool_calls=[{
        "id": "new-call", "name": "local_task", "args": {}, "type": "tool_call"
    }])
    request = recall_original(archives, first).as_reference(request)
    result = ToolMessage(id="result", tool_call_id="new-call", content="new result")
    with pytest.raises(ValueError, match="cannot contain new tool calls"):
        archives.archive(
            thread_id="thread-1", archive_key="bad",
            messages=window(request, result), keep_recent=1,
        )
