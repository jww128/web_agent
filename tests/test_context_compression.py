import json
from copy import deepcopy

import pytest
from httpx import ReadTimeout, Request
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, message_to_dict
from langgraph.graph.message import add_messages
from openai import APITimeoutError

from web_agent.context.compression import _ContextCompressor
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference, _reference
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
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


def test_batches_keep_previous_summary_and_bound_full_requests(tmp_path):
    from web_agent.shared.input_budget import count_for_window
    from web_agent.context.summary_batches import SUMMARY_EXTRA

    class IncrementalModel(Model):
        def invoke(self, messages):
            self.calls.append(deepcopy(messages))
            return AIMessage(content=summary(f"intermediate-{len(self.calls)}"))

    model = IncrementalModel()
    state = initial()
    state["messages"] = [
        *state["messages"][:2],
        *[AIMessage(id=f"batch-{i}", content="evidence" * 700) for i in range(25)],
        state["messages"][-1],
    ]
    state["summary"] = summary("previous-epoch")
    result = _ContextCompressor(store(tmp_path), model, input_limit=16384).prepare(
        thread_id="t", state=state, keep_recent=1,
    )
    assert result.status == "ready" and result.epoch == 1
    assert len(model.calls) > 1
    seen = []
    for i, call in enumerate(model.calls):
        assert count_for_window(call, extra=SUMMARY_EXTRA).guard_tokens <= 16384
        request = json.loads(call[1].content)
        expected = f"intermediate-{i}" if i else "previous-epoch"
        assert json.loads(request["existing_summary"])["target_info"] == expected
        seen.extend(entry["reference"]["message_id"] for entry in request["history"])
    assert seen == [f"batch-{i}" for i in range(25)]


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


def test_success_prepares_only_and_uses_full_task_and_process(tmp_path):
    events, state, model = store(tmp_path), initial(), Model()
    original = deepcopy(state)
    result = _ContextCompressor(events, model).prepare(thread_id="t", state=state, keep_recent=1)
    assert result.status == "ready"
    assert state == original
    assert len(model.calls) == 1
    prompt = json.loads(model.calls[0][1].content)
    assert prompt["task"] == message_to_dict(state["messages"][1])
    assert prompt["history"][0]["message"] == message_to_dict(state["messages"][2])
    assert "RECENT_CONTENT_NOT_FOR_SUMMARY" not in model.calls[0][1].content
    assert not list(e for e in events.iter_events("t") if e.event_type == EventType.CHECKPOINT)
    update = result.as_update(state)
    after = applied(state, update)
    assert [m.id for m in after["messages"]] == ["system", "task", "tail"]
    assert after["messages"] == [original["messages"][i] for i in [0, 1, 3]]
    assert after["epoch"] == 1
    assert after["summary_ref"] == result.reference.to_dict()
    # 每次生成独立更新，调用者修改字典不会污染已保存结果。
    update["summary_ref"]["message_id"] = "changed"
    assert result.as_update(state)["summary_ref"] == result.reference.to_dict()


def test_default_retains_twelve_and_complete_tool_group(tmp_path):
    state = initial()
    state["messages"] = state["messages"][:3] + [
        AIMessage(id="call", content="reasoning", tool_calls=[dict(id="c", name="local", args={})]),
        ToolMessage(id="result", tool_call_id="c", content="TOOL_RESULT_" + "z" * 1200),
        *[AIMessage(id=f"new-{i}", content=f"new {i}") for i in range(11)],
    ]
    result = _ContextCompressor(store(tmp_path), Model()).prepare(thread_id="t", state=state)
    assert result.status == "ready"
    assert result.removed_ids == ("old",)
    assert len(applied(state, result.as_update(state))["messages"]) == 15


def test_completed_tool_results_are_not_truncated(tmp_path):
    state, model = initial(), Model()
    state["messages"][2:3] = [
        AIMessage(id="call", content="FULL_REASONING", tool_calls=[dict(id="c", name="local", args={})]),
        ToolMessage(id="result", tool_call_id="c", content="tool-data" * 500),
    ]
    result = _ContextCompressor(store(tmp_path), model).prepare(thread_id="t", state=state, keep_recent=1)
    assert result.status == "ready"
    data = json.loads(model.calls[0][1].content)
    assert data["history"][1]["message"]["data"]["content"] == "tool-data" * 500


def test_short_window_skips_model_and_writes(tmp_path):
    events, state, model = store(tmp_path), initial(), Model()
    result = _ContextCompressor(events, model).prepare(thread_id="t", state=state)
    assert result.status == "skipped"
    assert result.as_update(state) == {}
    assert model.calls == []
    assert list(events.iter_events("t")) == []


@pytest.mark.parametrize(("response", "reason"), [
    (AIMessage(content="not json"), "invalid_summary"),
    (AIMessage(content="{}"), "invalid_summary"),
    (AIMessage(content=json.dumps(dict(target_info=1, attempts="a", leads="b", knowledge="c"))), "invalid_summary"),
    (AIMessage(content=json.dumps(dict(target_info="", attempts=" ", leads="", knowledge=""))), "invalid_summary"),
    (AIMessage(content=summary("x")[:-1] + ', "extra":"bad"}'), "invalid_summary"),
    (AIMessage(content=summary("x")[:-1] + ', "leads":"duplicate"}'), "invalid_summary"),
    (AIMessage(content="", tool_calls=[dict(id="c", name="local", args={})]), "invalid_summary"),
    (HumanMessage(content=summary("wrong role")), "invalid_summary"),
    (AIMessage(content=summary("sample"), response_metadata={"finish_reason": "length"}), "summary_truncated"),
    (AIMessage(
        content="", response_metadata={"finish_reason": "length"},
        invalid_tool_calls=[dict(id="c", name="local", args="{", error="incomplete")],
    ), "summary_truncated"),
])
def test_bad_summary_keeps_state_and_raw_archive(tmp_path, response, reason):
    events, state, model = store(tmp_path), initial(), Model(response)
    original = deepcopy(state)
    checkpoint = CheckpointStore(events).save(
        thread_id="t", checkpoint_key="initial", state=state, next_node="compress",
        context_ref=ContextSnapshotStore(events.blob_store).save(messages=state["messages"]),
    )
    result = _ContextCompressor(events, model).prepare(thread_id="t", state=state, keep_recent=1)
    assert result.status == "failed" and result.reason == reason
    assert result.as_update(state) == {} and state == original
    restored = restore(store(tmp_path))
    assert restored.checkpoint_event_id == checkpoint.event_id and restored.to_state() == original
    assert len(model.calls) == 2
    assert len(model.calls[1][1].content) < len(model.calls[0][1].content)
    archived = [e for e in events.iter_events("t") if e.event_type == EventType.MESSAGE_ARCHIVE]
    assert len(archived) == 1
    entry = events.load_content(archived[0])["entries"][0]
    assert _HistoryArchiveStore(events).read(
        thread_id="t", archive_event_id=archived[0].event_id, message_id=entry["message_id"],
    ).message.content == original["messages"][2].content


@pytest.mark.parametrize(("error", "reason"), [
    (RuntimeError("private provider detail"), "model_failed"),
    (TimeoutError("private provider detail"), "summary_timeout"),
    (ReadTimeout("private provider detail"), "summary_timeout"),
    (APITimeoutError(request=Request("POST", "https://fixture.invalid/summary")), "summary_timeout"),
])
def test_model_failure_has_no_retry_and_keeps_current_checkpoint(tmp_path, caplog, error, reason):
    events, state, model = store(tmp_path), initial(), Model(error=error)
    snapshots = ContextSnapshotStore(events.blob_store)
    before = CheckpointStore(events).save(
        thread_id="t", checkpoint_key="initial", state=state, next_node="compress",
        context_ref=snapshots.save(messages=state["messages"]),
    )
    result = _ContextCompressor(events, model).prepare(thread_id="t", state=state, keep_recent=1)
    assert result.status == "failed" and result.reason == reason and len(model.calls) == 1
    assert result.as_update(state) == {}
    assert CheckpointStore(events).load_latest(thread_id="t").event_id == before.event_id
    assert restore(events).to_state() == state
    assert reason in caplog.text and str(error) not in caplog.text


def test_stopped_model_keeps_raw_data_and_propagates_stop(tmp_path):
    events, state = store(tmp_path), initial()
    with pytest.raises(KeyboardInterrupt):
        _ContextCompressor(events, Model(error=KeyboardInterrupt())).prepare(
            thread_id="t", state=state, keep_recent=1,
        )
    assert state["epoch"] == 0 and state["summary"] == ""
    assert len(list(events.iter_events("t"))) == 3  # 原文 + 调用开始/取消
    retried = _ContextCompressor(events, Model()).prepare(thread_id="t", state=state, keep_recent=1)
    assert retried.status == "ready"


def test_prepared_result_reused_after_restart_without_another_model_call(tmp_path):
    state, model = initial(), Model()
    first = _ContextCompressor(store(tmp_path), model).prepare(thread_id="t", state=state, keep_recent=1)
    events, unavailable = store(tmp_path), Model(error=AssertionError("must not invoke"))
    second = _ContextCompressor(events, unavailable).prepare(thread_id="t", state=state, keep_recent=1)
    assert second == first and unavailable.calls == []
    assert len(list(events.iter_events("t"))) == 4  # 两次归档 + 一次模型调用的两条记录
    assert events.get_by_dedupe_key(thread_id="another", dedupe_key="unknown") is None


def test_commit_and_restore_current_summary_reference_and_exact_window(tmp_path):
    events, state = store(tmp_path), initial()
    result = _ContextCompressor(events, Model()).prepare(thread_id="t", state=state, keep_recent=1)
    update = commit(events, state, result)
    view = restore(store(tmp_path))
    assert view.next_node == "next"
    assert view.to_state() == applied(state, update)
    assert view.to_state()["summary_ref"] == result.reference.to_dict()
    assert json.loads(_ContextCompressor(events, Model()).read_summary(
        thread_id="t", reference=result.reference,
    ).content)["主体消息"]["原文"]["data"]["content"] == result.summary


def test_failed_checkpoint_commit_can_reuse_saved_summary(tmp_path, monkeypatch):
    events, state, model = store(tmp_path), initial(), Model()
    compressor = _ContextCompressor(events, model)
    result = compressor.prepare(thread_id="t", state=state, keep_recent=1)
    original = CheckpointStore.save
    def fail(*args, **kwargs):
        raise OSError("local test write failure")
    monkeypatch.setattr(CheckpointStore, "save", fail)
    with pytest.raises(OSError):
        commit(events, state, result)
    assert state["epoch"] == 0
    monkeypatch.setattr(CheckpointStore, "save", original)
    replay = compressor.prepare(thread_id="t", state=state, keep_recent=1)
    commit(events, state, replay)
    assert restore(events).to_state()["epoch"] == 1
    assert len(model.calls) == 1


def test_three_versions_link_previous_and_new_raw_without_recursive_body_expansion(tmp_path):
    events, state = store(tmp_path), initial()
    results = []
    for index in range(3):
        model = Model(AIMessage(content=summary(f"VERSION_{index}")))
        compressor = _ContextCompressor(events, model)
        result = compressor.prepare(thread_id="t", state=state, keep_recent=1)
        assert result.status == "ready"
        assert json.loads(model.calls[0][1].content)["existing_summary"] == state["summary"]
        results.append(result)
        state = applied(state, commit(events, state, result))
        state["messages"].append(AIMessage(id=f"next-{index}", content=f"new {index}"))
    latest = _HistoryArchiveStore(events).read_available(thread_id="t", reference=results[2].reference)
    assert latest.sources[0] == results[1].reference
    assert results[0].reference not in latest.sources
    assert "VERSION_1" not in latest.message.content and "VERSION_0" not in latest.message.content
    display = json.loads(compressor.read_summary(thread_id="t", reference=results[2].reference).content)
    assert display["主体消息"]["原文"]["data"]["content"] == results[2].summary
    assert any(item["引用"] == results[1].reference.to_dict() for item in display["关联资料"])
    assert all(item["引用"] != results[0].reference.to_dict() for item in display["关联资料"])
    assert results[0].reference.to_dict() in display["关联资料"][0]["未展开引用"]


def test_legacy_summary_without_reference_is_saved_exactly_once(tmp_path):
    events, state, model = store(tmp_path), initial(), Model()
    legacy = summary("LEGACY_FULL_TEXT")
    state.update(summary=legacy, epoch=4)
    compressor = _ContextCompressor(events, model)
    result = compressor.prepare(thread_id="t", state=state, keep_recent=1)
    assert result.status == "ready" and result.epoch == 5
    prompt = json.loads(model.calls[0][1].content)
    ref = _reference(prompt["previous_summary_ref"])
    previous = _HistoryArchiveStore(events).read_available(thread_id="t", reference=ref)
    assert previous.message.content == legacy
    assert previous.message.additional_kwargs["summary_version"]["epoch"] == 4
    assert previous.sources == ()
    assert compressor.prepare(thread_id="t", state=state, keep_recent=1) == result
    assert len(list(events.iter_events("t"))) == 5 and len(model.calls) == 1


@pytest.mark.parametrize("change", ["messages", "summary", "summary_ref", "epoch"])
def test_stale_prepared_update_rejected(tmp_path, change):
    state = initial()
    result = _ContextCompressor(store(tmp_path), Model()).prepare(thread_id="t", state=state, keep_recent=1)
    if change == "messages":
        state["messages"][-1].content = "changed"
    elif change == "summary":
        state["summary"] = summary("changed")
    elif change == "summary_ref":
        state["summary_ref"] = dict(archive_event_id="missing", message_id="missing")
    else:
        state["epoch"] = 1
    with pytest.raises(ValueError, match="window version"):
        result.as_update(state)


def test_foreign_or_mismatching_previous_summary_is_rejected_before_model(tmp_path):
    events, state = store(tmp_path), initial()
    result = _ContextCompressor(events, Model()).prepare(thread_id="t", state=state, keep_recent=1)
    state = applied(state, result.as_update(state))
    state["messages"].append(AIMessage(id="next", content="new"))
    for thread_id in ["other", "t"]:
        model = Model()
        if thread_id == "t":
            state["summary"] = summary("does not match record")
        failure = _ContextCompressor(events, model).prepare(thread_id=thread_id, state=state, keep_recent=1)
        assert failure.reason == "history_unavailable" and model.calls == []


def test_missing_summary_can_be_read_as_placeholder(tmp_path):
    display = _ContextCompressor(store(tmp_path), Model()).read_summary(
        thread_id="t", reference=_HistoryReference("absent", "summary"),
    )
    parsed = json.loads(display.content)
    assert parsed["主体消息"]["原文"] is None
    assert parsed["缺失项"][0]["标识"] == "主体"


@pytest.mark.parametrize("error_type", [OSError, TimeoutError])
def test_archive_failure_never_calls_model_or_changes_state(tmp_path, monkeypatch, error_type):
    events, state, model = store(tmp_path), initial(), Model()
    compressor = _ContextCompressor(events, model)
    def fail(**kwargs):
        raise error_type("test archive failure")
    monkeypatch.setattr(compressor.archives, "archive", fail)
    result = compressor.prepare(thread_id="t", state=state, keep_recent=1)
    assert result.reason == "storage_failed" and model.calls == []
    assert state == initial() and result.as_update(state) == {}


def test_summary_write_failure_leaves_raw_and_no_window_update(tmp_path, monkeypatch):
    events, state, model = store(tmp_path), initial(), Model()
    compressor = _ContextCompressor(events, model)
    def fail(*args, **kwargs):
        raise OSError("test summary write failure")
    monkeypatch.setattr(compressor, "_save_version", fail)
    result = compressor.prepare(thread_id="t", state=state, keep_recent=1)
    assert result.reason == "storage_failed" and len(model.calls) == 1
    assert result.as_update(state) == {} and state == initial()
    assert len(list(events.iter_events("t"))) == 3  # 归档保留，调用记录不等于摘要发布
