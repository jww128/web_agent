"""Offline fixed-range branch summaries with bounded requests and durable batches."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from web_agent.runtime.rollback.summary import SUMMARY_SECTIONS
from web_agent.context.settings import ContextSettings
from web_agent.shared.input_budget import count_for_window
from web_agent.context.summary_batches import SUMMARY_EXTRA
from web_agent.tests.support import rollback_loop as loop
from web_agent.runtime.rollback.batches import BranchSummaryBatcher
from web_agent.runtime.rollback.summary import prepare_branch_summary
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.rollback.runtime import _use_batch_policy, prepare_rollback


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("branch batch tests must not connect")
    monkeypatch.setattr("socket.create_connection", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)
    monkeypatch.setattr("socket.getaddrinfo", unexpected)
    monkeypatch.setenv("WEB_AGENT_RAG_ENABLED", "false")


def test_graph_large_branch_is_fully_partitioned_before_window_switch(tmp_path, monkeypatch):
    limit = 6000
    text = "BEGIN_SYNTHETIC_LONG_RECORD" + "中性记录" * 5000 + "END_SYNTHETIC_LONG_RECORD"
    replies = loop.primary_replies

    def larger(eligible=True):
        return [AIMessage(content=text) if isinstance(item, AIMessage) and item.content == "Sample recorded" else item
                for item in replies(eligible)]

    monkeypatch.setattr(loop, "primary_replies", larger)
    monkeypatch.setattr(loop, "ContextSettings", lambda *args, **kwargs: ContextSettings(
        *args, **{**kwargs, "summary_input_limit": limit}))
    seen = []

    def summarize(self, messages):
        self.calls += 1
        assert count_for_window(messages, extra=SUMMARY_EXTRA).guard_tokens <= limit
        payload = json.loads(messages[-1].content)
        seen.extend(record["text"] for record in payload["records"])
        summary = {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Count retained", "fact_ids": payload["scope"]["fact_ids"], "event_ids": []}]
        return AIMessage(content=json.dumps(summary))

    monkeypatch.setattr(loop.SummaryModel, "invoke", summarize)
    _, _, loader, secondary, _, _ = loop.start_loop(tmp_path, monkeypatch, failure="invalid")
    assert loader.load_latest(thread_id="t").to_state()["branch_control"]["rollback_count"] == 1
    assert secondary.calls > 1
    assert text in "".join(seen)


class Source:
    def __init__(self, path, texts=None, environment=None):
        self.path = path
        self.events = EventStore(path / "events.sqlite3", BlobStore(path / "blobs"))
        self.records = []
        for index, text in enumerate(texts or ["synthetic record " * 70] * 5):
            event = self.events.append(thread_id="sample", event_type=EventType.STATE_CHANGE,
                                       content={"fixture": index})
            self.records.append({"event_id": event.event_id, "sequence": event.sequence,
                                 "message_id": f"message-{index}", "role": "human", "text": text})
        self.environment = environment or {}
        self.checkpoint = CheckpointStore(self.events).save(thread_id="sample", checkpoint_key="source", next_node=None,
            state={"facts": {"f": {"kind": "verified", "supersedes": []}}, "environment": self.environment})

    def prepare(self, model, *, limit=2400, output_limit=2048, key="new", fixed=None, records=None):
        def payload(scope):
            return {"scope": scope, "facts": {"f": {"kind": "verified"}}, "environment": self.environment,
                    "records": self.records if records is None else records, **(fixed or {})}
        batcher = BranchSummaryBatcher(payload=payload,
            make_request=lambda value: [AIMessage(content=json.dumps(value, ensure_ascii=False))],
            measure=lambda messages: count_for_window(messages, extra=SUMMARY_EXTRA), invoke=model,
            input_limit=limit, output_limit=output_limit, model_name="synthetic")
        return prepare_branch_summary(self.events, thread_id="sample", summary_key=key, branch_id="branch-a",
            checkpoint_event_id=self.checkpoint.event_id, start_sequence=1,
            evaluate=lambda _: pytest.fail("legacy evaluator used"), batcher=batcher)


class Model:
    def __init__(self, override=None):
        self.calls = []
        self.override = override

    def __call__(self, messages):
        payload = json.loads(messages[0].content)
        self.calls.append(deepcopy(payload))
        if self.override:
            return self.override(payload, len(self.calls))
        summary = deepcopy(payload["existing_summary"]) or {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Synthetic count retained", "fact_ids": ["f"], "event_ids": []}]
        return AIMessage(content=json.dumps(summary), additional_kwargs={"reasoning_content": "SYNTHETIC_PRIVATE_PLACEHOLDER"})


def test_full_unicode_record_and_final_result_reuse_after_reopen(tmp_path):
    text = "第一片起点" + "中性文本\n" * 1500 + "最后一片终点"
    source = Source(tmp_path, [text])
    model = Model()
    saved = source.prepare(model)
    assert source.events.load_content(saved)["status"] == "ready"
    sent = [row for request in model.calls for row in request["records"]]
    assert "".join(row["text"] for row in sent) == text and len(model.calls) > 1
    assert all(row["event_id"] == source.records[0]["event_id"] for row in sent)
    assert [row["text_span"]["start"] for row in sent] == [0, *[row["text_span"]["end"] for row in sent[:-1]]]
    count = len(model.calls)
    source.events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    assert source.prepare(Model(lambda *_: pytest.fail("final summary replayed"))) == saved
    assert len(model.calls) == count
    rows = [source.events.load_content(e) for e in source.events.iter_events("sample")
            if e.event_type == EventType.BRANCH_SUMMARY_BATCH_FINISHED]
    assert "SYNTHETIC_PRIVATE_PLACEHOLDER" not in json.dumps(rows)


@pytest.mark.parametrize("when", ["before_next_start", "after_second_result"])
def test_completed_batches_reused_after_publication_boundary_failure(tmp_path, monkeypatch, when):
    source = Source(tmp_path)
    model = Model()
    append = source.events.append

    def interrupted(**kwargs):
        data = kwargs["content"]
        start = kwargs["event_type"] == EventType.BRANCH_SUMMARY_BATCH_STARTED and data["batch"] == 2
        finish = kwargs["event_type"] == EventType.BRANCH_SUMMARY_BATCH_FINISHED and data["binding"]["batch"] == 2
        if (when == "before_next_start" and start) or (when == "after_second_result" and finish):
            if when == "after_second_result":
                append(**kwargs)
            raise OSError("synthetic batch publication interruption")
        return append(**kwargs)

    monkeypatch.setattr(source.events, "append", interrupted)
    with pytest.raises(OSError, match="publication"):
        source.prepare(model)
    original = deepcopy(model.calls)
    source.events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    result = source.prepare(model)
    assert source.events.load_content(result)["status"] == "ready"
    assert all(new != old for new in model.calls[len(original):] for old in original)


def test_started_without_result_stays_unknown_without_second_model_call(tmp_path):
    source = Source(tmp_path)
    model = Model(lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        source.prepare(model)
    unused = Model(lambda *_: pytest.fail("unknown batch was replayed"))
    result = source.prepare(unused)
    assert source.events.load_content(result)["reason"] == "interrupted_attempt" and unused.calls == []


def test_configuration_change_cannot_bypass_unknown_batch(tmp_path):
    source = Source(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        source.prepare(Model(lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())))
    unused = Model(lambda *_: pytest.fail("changed policy replayed unknown input"))
    with pytest.raises(ValueError, match="dedupe|collision"):
        source.prepare(unused, limit=3000)
    assert unused.calls == []


def test_fixed_payload_overflow_has_specific_reason_and_zero_calls(tmp_path):
    source = Source(tmp_path)
    model = Model(lambda *_: pytest.fail("fixed payload overflow called model"))
    result = source.prepare(model, fixed={"facts": {"synthetic": "f" * 12000}})
    data = source.events.load_content(result)
    assert data["reason"] == "summary_input_too_large" and data["completed_batches"] == 0
    assert model.calls == []
    assert not any(e.event_type == EventType.BRANCH_SUMMARY_BATCH_STARTED for e in source.events.iter_events("sample"))


def test_cumulative_summary_overflow_does_not_repeat_same_request(tmp_path):
    source = Source(tmp_path)
    def large(payload, number):
        summary = {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "x" * 6000, "fact_ids": ["f"], "event_ids": []}]
        return AIMessage(content=json.dumps(summary))
    model = Model(large)
    result = source.prepare(model)
    assert source.events.load_content(result)["reason"] == "summary_input_too_large" and len(model.calls) == 1


def test_each_failed_batch_retries_once_without_repeating_successful_prefix(tmp_path):
    source = Source(tmp_path)
    def reply(payload, number):
        if number == 2:
            raise TimeoutError("synthetic timeout")
        summary = {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Retained", "fact_ids": ["f"], "event_ids": []}]
        return AIMessage(content=json.dumps(summary))
    model = Model(reply)
    result = source.prepare(model)
    assert source.events.load_content(result)["status"] == "ready"
    assert model.calls[1] == model.calls[2] and model.calls[0] != model.calls[1]
    outcomes = [source.events.load_content(e) for e in source.events.iter_events("sample")
                if e.event_type == EventType.BRANCH_SUMMARY_BATCH_FINISHED]
    assert sum(row["status"] == "failed" for row in outcomes) == 1


def test_failed_batch_is_bounded_and_final_failure_reused(tmp_path):
    source = Source(tmp_path)
    model = Model(lambda *_: AIMessage(content="{}"))
    result = source.prepare(model)
    assert len(model.calls) == 2 and source.events.load_content(result)["reason"] == "invalid_summary"
    assert source.prepare(Model(lambda *_: pytest.fail("failed final result replayed"))) == result


def test_previous_citations_cannot_be_dropped_by_later_batches(tmp_path):
    source = Source(tmp_path)
    def reply(payload, number):
        summary = {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Retained", "fact_ids": ["f"],
                                "event_ids": [source.records[0]["event_id"]] if number == 1 else []}]
        return AIMessage(content=json.dumps(summary))
    result = source.prepare(Model(reply))
    assert source.events.load_content(result)["reason"] == "summary_history_lost"


def test_future_evidence_is_rejected(tmp_path):
    source = Source(tmp_path)
    future = source.events.append(thread_id="sample", event_type=EventType.STATE_CHANGE, content={"fixture": "future"})
    def reply(payload, number):
        summary = {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Future must fail", "fact_ids": [], "event_ids": [future.event_id]}]
        return AIMessage(content=json.dumps(summary))
    result = source.prepare(Model(reply))
    assert source.events.load_content(result)["reason"] == "invalid_reference"


@pytest.mark.parametrize("error_type,started_only,ready,expected", [
    ("ContextBudgetExceeded", False, False, True), ("AuthenticationError", False, False, False),
    ("ContextBudgetExceeded", True, False, False), (None, False, True, False),
])
def test_old_prepared_failure_only_reopens_confirmed_local_budget_failures(tmp_path, error_type, started_only, ready, expected):
    source = Source(tmp_path)
    pending = {"key": "rollback:synthetic"}
    for attempt in (1, 2):
        key = f"branch-summary:{pending['key']}:attempt:{attempt}"
        if started_only and attempt == 2:
            source.events.append(thread_id="sample", event_type=EventType.BRANCH_SUMMARY_STARTED,
                                 dedupe_key=key + ":started", content={"attempt": attempt})
        else:
            source.events.append(thread_id="sample", event_type=EventType.BRANCH_SUMMARY_FINISHED,
                dedupe_key=key + ":finished", content={"status": "ready" if ready else "failed",
                                                      "reason": "model_failed", "error_type": error_type})
    source.events.append(thread_id="sample", event_type=EventType.ROLLBACK_PREPARED,
        dedupe_key="old-prepared", content={"status": "ready" if ready else "failed", "reason": "model_failed"})
    assert _use_batch_policy(source.events, "sample", pending, "old-prepared") == expected


def test_environment_history_accumulates_before_final_frozen_projection(tmp_path):
    source = Source(tmp_path, ["record " * 170] * 3)
    ids = [row["event_id"] for row in source.records]
    source.environment = {"count": {"verified": True, "value": 12, "evidence_refs": [ids[1]]}}
    source.checkpoint = CheckpointStore(source.events).save(thread_id="sample", checkpoint_key="with-environment",
        next_node=None, state={"facts": {"f": {"kind": "verified", "supersedes": []}}, "environment": source.environment})
    observed_prefix = []

    def reply(payload, number):
        summary = deepcopy(payload["existing_summary"]) or {section: [] for section in SUMMARY_SECTIONS}
        summary["overview"] = [{"text": "Count retained", "fact_ids": ["f"], "event_ids": []}]
        changes = summary["environment_changes"][0]["changes"] if summary["environment_changes"] else []
        seen = {ref for change in changes for ref in change["event_ids"]}
        for row in payload["records"]:
            ref = row["event_id"]
            if ref in seen:
                continue
            index = ids.index(ref)
            before = {"known": bool(changes) and changes[-1]["after"]["known"],
                      "value": changes[-1]["after"]["value"] if changes else None}
            changes.append({"before": before,
                "after": {"known": index != 2, "value": (10 if index == 0 else 12) if index != 2 else None},
                "outcome": "unknown" if index == 2 else "changed", "event_ids": [ref]})
            seen.add(ref)
        if changes:
            latest = changes[-1]
            confirmed = next(change for change in reversed(changes) if change["outcome"] != "unknown")
            summary["environment_changes"] = [{"object_id": "sample", "field": "count", "summary": "Synthetic count history",
                "changes": changes, "current_state": {**latest["after"], "event_ids": latest["event_ids"],
                    "reason": "missing_result" if latest["outcome"] == "unknown" else "confirmed"},
                "last_verified_state": {**confirmed["after"], "event_ids": confirmed["event_ids"]}}]
        if payload["existing_summary"]:
            observed_prefix.append(deepcopy(payload["existing_summary"]))
        return AIMessage(content=json.dumps(summary))

    model = Model(reply)
    result = source.prepare(model, limit=3000)
    saved = source.events.load_content(result)
    assert saved["status"] == "ready" and len(model.calls) >= 3
    environment = saved["summary"]["environment_changes"][0]
    assert [change["event_ids"][0] for change in environment["changes"]] == ids
    assert environment["current_state"]["reason"] == "missing_result"
    assert environment["last_verified_state"]["value"] == 12
    # Draft prefixes retain their own claims; frozen final value 12 must not rewrite prefix value 10.
    assert observed_prefix[0]["environment_changes"][0]["current_state"]["known"]
    assert observed_prefix[0]["environment_changes"][0]["last_verified_state"]["value"] == 10


def test_oversized_tool_group_preserves_all_record_bodies_and_group_identity(tmp_path):
    source = Source(tmp_path, ["official reply " * 130, "tool result A " * 130, "tool result B " * 130])
    source.records[0].update(role="ai", tool_call_ids=["a", "b"])
    source.records[1].update(role="tool", tool_call_id="a")
    source.records[2].update(role="tool", tool_call_id="b")
    model = Model()
    result = source.prepare(model)
    assert source.events.load_content(result)["status"] == "ready"
    sent = [row for payload in model.calls for row in payload["records"]]
    assert len({row["message_group"] for row in sent}) == 1
    for row in source.records:
        assert "".join(piece["text"] for piece in sent if piece["event_id"] == row["event_id"]) == row["text"]


def test_missing_tool_result_does_not_call_model(tmp_path):
    source = Source(tmp_path)
    source.records[0].update(role="ai", tool_call_ids=["missing"])
    model = Model()
    result = source.prepare(model)
    assert source.events.load_content(result)["reason"] == "incomplete_tool_pairs" and model.calls == []


def test_unpublished_model_result_is_unknown_after_write_failure(tmp_path, monkeypatch):
    source = Source(tmp_path)
    model = Model()
    append = source.events.append
    def fail(**kwargs):
        if kwargs["event_type"] == EventType.BRANCH_SUMMARY_BATCH_FINISHED:
            raise OSError("synthetic result publication failure")
        return append(**kwargs)
    monkeypatch.setattr(source.events, "append", fail)
    with pytest.raises(OSError):
        source.prepare(model)
    monkeypatch.setattr(source.events, "append", append)
    saved = source.prepare(Model(lambda *_: pytest.fail("unpublished result was replayed")))
    assert source.events.load_content(saved)["reason"] == "interrupted_attempt" and len(model.calls) == 1


def test_pending_rollback_policy_change_is_rejected_before_any_model_call(tmp_path):
    source = Source(tmp_path)
    pending = {"key": "rollback:synthetic", "branch_id": "branch-a", "checkpoint_event_id": source.checkpoint.event_id}
    source.events.append(thread_id="sample", event_type=EventType.BRANCH_SUMMARY_POLICY,
                         dedupe_key="branch-summary-policy:" + pending["key"], content={"policy": "first"})
    with pytest.raises(ValueError, match="policy changed"):
        prepare_rollback(source.events, {"branch_control": {"preparation": pending}}, thread_id="sample", input_budget=10000,
            evaluate=lambda _: pytest.fail("model called"), request_builder=lambda _: {}, compress=lambda *_: {},
            summary_batcher=SimpleNamespace(policy_id="different"), on_progress=None)


def test_legacy_ready_summary_and_candidate_survive_upgrade_without_model_replay(tmp_path, monkeypatch):
    from web_agent.workflow import rollback_nodes
    original = rollback_nodes.BranchSummaryBatcher
    monkeypatch.setattr(rollback_nodes, "BranchSummaryBatcher", lambda **kwargs: None)
    _, persistence, loader, secondary, primary, settings = loop.start_loop(tmp_path, monkeypatch, interrupt_commit="prepared")
    assert secondary.calls == 1
    monkeypatch.setattr(rollback_nodes, "BranchSummaryBatcher", original)
    from web_agent.runtime.execution import resume_thread
    def build(entry):
        return loop.workflow.build_graph(persistence=persistence, entry_node=entry, settings=settings,
            services=SimpleNamespace(model=primary, summarizer=secondary, recon_tools=[loop.fixture_import], exploit_tools=[]),
            registered_fact_fields={"fixture_import": ("rows",)})
    resumed = resume_thread(thread_id="t", loader=loader, graph_factory=build)
    assert resumed["branch_control"]["rollback_count"] == 1 and secondary.calls == 1
