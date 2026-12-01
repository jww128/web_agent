from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.observability.events import EventRecorder
from web_agent.model_calls import ApiBudget, ApiBudgetExceeded, ModelCallRecorder, call_records, normalize_usage
from web_agent.tests.eval_context_live import aggregate, grade_readback


def store(tmp_path):
    return EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))


def answer(inputs=100, outputs=10, cache=40, creation=20):
    return AIMessage(content="answer", usage_metadata={
        "input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs,
        "input_token_details": {"cache_read": cache, "cache_creation": creation},
    })


def invoke(observer, response=None, **kwargs):
    return observer.invoke(call=lambda: response or answer(), messages=[SystemMessage(content="fixed"), HumanMessage(content="task")],
        thread_id="t", role="primary", stage="test", epoch=0, model_name="deepseek-flash", max_output=100, **kwargs)


def test_usage_missing_stays_unknown_and_creation_is_not_a_cache_hit():
    assert normalize_usage(AIMessage(content="text"))["cache_read"] is None
    usage = normalize_usage(answer())
    assert usage["cache_hit_rate"] == .4 and usage["cache_creation"] == 20


def test_raw_deepseek_cache_fields_override_standardized_values():
    message = answer()
    message.response_metadata["token_usage"] = {"prompt_cache_hit_tokens": 80}
    assert normalize_usage(message)["cache_hit_rate"] == .8
    message.response_metadata["token_usage"]["prompt_cache_hit_tokens"] = 200
    assert normalize_usage(message)["cache_read"] is None


def test_started_and_finished_link_usage_and_redacted_response_blob(tmp_path):
    events = store(tmp_path)
    response = answer()
    response.id = "provider-response"
    response.additional_kwargs["reasoning_content"] = "local reasoning trace"
    observer = ModelCallRecorder(events)
    assert invoke(observer, response) == response
    row = call_records(events, "t")[0]
    assert row["result"]["status"] == "succeeded"
    assert row["result"]["elapsed_ms"] >= 0
    assert row["result"]["usage"]["input_tokens"] == 100
    assert row["result"]["response_ref"]
    assert "answer" not in str(row)
    assert "answer" in events.blob_store.get_text(row["result"]["response_ref"])
    assert "local reasoning trace" not in events.blob_store.get_text(row["result"]["response_ref"])
    EventRecorder(events).record_message(thread_id="t", message=response)
    snapshot = events.get_latest_event("t", event_type=EventType.MESSAGE_SNAPSHOT)
    assert snapshot.content_ref == row["result"]["response_ref"]


def test_same_request_has_same_hash_but_separate_attempts(tmp_path):
    events = store(tmp_path)
    observer = ModelCallRecorder(events)
    invoke(observer)
    invoke(observer)
    rows = call_records(events, "t")
    assert rows[0]["request_hash"] == rows[1]["request_hash"]
    assert rows[0]["call_id"] != rows[1]["call_id"]
    assert rows[0]["request_ref"] == rows[1]["request_ref"]


def test_calibrated_count_does_not_reduce_fee_reservation(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "t")
    invoke(ModelCallRecorder(events), budget=budget, estimated_input=1, input_count_method="deepseek-v41-text")
    row = call_records(events, "t")[0]
    assert row["estimated_input"] == 1
    assert row["input_count_method"] == "deepseek-v41-text"
    assert Decimal(row["budget"]["reserved_cny"]) > budget.prices.cost(1, 100)


def test_scope_caps_apply_after_reopening_the_shared_ledger(tmp_path):
    events = store(tmp_path)
    observer = ModelCallRecorder(events)
    invoke(observer, budget=ApiBudget(events, "t"))
    scoped = ApiBudget(events, "t", scope="phase", scope_limit_cny="0.50", scope_max_calls=1)
    invoke(observer, answer(inputs=1, outputs=1, cache=0), budget=scoped)
    reopened = store(tmp_path)
    assert ApiBudget(reopened, "t").ledger()[1] == 2
    cap = ApiBudget(reopened, "t", scope="phase", scope_limit_cny="0.50", scope_max_calls=1)
    with pytest.raises(ApiBudgetExceeded, match="验收子预算"):
        invoke(ModelCallRecorder(reopened), budget=cap)
    reserved, _ = cap.ledger(scope="phase", reserved_only=True)
    fee_cap = ApiBudget(reopened, "t", scope="phase", scope_limit_cny=str(reserved * Decimal("1.5")), scope_max_calls=8)
    with pytest.raises(ApiBudgetExceeded, match="验收子预算"):
        invoke(ModelCallRecorder(reopened), budget=fee_cap)
    assert len(call_records(reopened, "t")) == 2


def test_failed_attempt_keeps_reservation_and_hides_exception_text(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "t")
    def fail():
        raise RuntimeError("private raw error detail")
    with pytest.raises(RuntimeError):
        ModelCallRecorder(events).invoke(call=fail, messages=[HumanMessage(content="task")], thread_id="t",
            role="secondary", stage="compression", epoch=2, model_name="deepseek-flash", max_output=100, budget=budget)
    rows = call_records(events, "t")
    assert rows[0]["result"]["error_type"] == "RuntimeError"
    assert "private raw error" not in str(rows)
    assert budget.ledger()[0] == Decimal(rows[0]["budget"]["reserved_cny"])


def test_unknown_usage_keeps_reservation_instead_of_becoming_free(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "t")
    invoke(ModelCallRecorder(events), AIMessage(content="unknown usage"), budget=budget)
    row = call_records(events, "t")[0]
    assert row["result"]["usage"]["input_tokens"] is None
    assert budget.ledger()[0] == Decimal(row["budget"]["reserved_cny"])


def test_budget_survives_reopen_and_blocks_before_call(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "t", max_calls=1)
    invoke(ModelCallRecorder(events), budget=budget)
    events = store(tmp_path)
    budget = ApiBudget(events, "t", max_calls=1)
    with pytest.raises(ApiBudgetExceeded):
        invoke(ModelCallRecorder(events), budget=budget)
    assert len(call_records(events, "t")) == 1


def test_unfinished_reservation_counts_after_stop(tmp_path, monkeypatch):
    events = store(tmp_path)
    budget = ApiBudget(events, "t", max_calls=1)
    original = events.append
    def append(**kwargs):
        if kwargs["event_type"] == EventType.MODEL_CALL_FINISHED:
            raise OSError("cannot write finished")
        return original(**kwargs)
    monkeypatch.setattr(events, "append", append)
    with pytest.raises(OSError):
        invoke(ModelCallRecorder(events), budget=budget)
    rows = call_records(events, "t")
    assert rows[0]["result"] is None and budget.ledger()[0] > 0
    with pytest.raises(ApiBudgetExceeded):
        budget.reserve(thread_id="t", model_name="deepseek-flash", estimated_input=100, max_output=100)


def test_actual_cache_pricing_and_weighted_aggregation(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "t")
    observer = ModelCallRecorder(events)
    invoke(observer, answer(100, 10, 90), budget=budget)
    invoke(observer, answer(300, 10, 30), budget=budget)
    invoke(observer, AIMessage(content="unknown"), budget=budget)
    report = aggregate(call_records(events, "t"))["primary:test"]
    assert report["cache_hit_rate_known_calls"] == .3
    assert report["known_cache_calls"] == 2 and report["calls"] == 3
    assert budget.ledger()[0] > 0


@pytest.mark.parametrize("bad", ["0", "10", "NaN", "Infinity"])
def test_budget_rejects_limits_outside_authorized_operating_threshold(tmp_path, bad):
    with pytest.raises(ValueError):
        ApiBudget(store(tmp_path), "t", limit_cny=bad)


def test_keyboard_interrupt_is_recorded_and_propagated(tmp_path):
    events = store(tmp_path)
    def stop():
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        ModelCallRecorder(events).invoke(call=stop, messages=[HumanMessage(content="task")], thread_id="t",
            role="secondary", stage="compression", epoch=0)
    assert call_records(events, "t")[0]["result"]["status"] == "cancelled"


def test_real_sdk_binds_json_mode_after_tools_without_network(tmp_path):
    from langchain_deepseek import ChatDeepSeek
    from web_agent.tools.packs.knowledge.history import make_history_tool
    model = ChatDeepSeek(model="deepseek-flash", api_key="local-placeholder-not-used", max_retries=0)
    bound = model.bind_tools([make_history_tool(store(tmp_path))]).bind(extra_body={"response_format": {"type": "json_object"}})
    assert bound.kwargs["extra_body"]["response_format"] == {"type": "json_object"}
    assert bound.kwargs["tools"][0]["function"]["name"] == "read_history"
    payload = model._get_request_payload([HumanMessage(content="JSON")], **bound.kwargs)
    assert "response_format" not in payload  # 不进入 SDK parse 的 strict 工具校验路径
    assert payload["extra_body"]["response_format"] == {"type": "json_object"}


def test_readback_marker_in_explanation_is_not_an_answer_pass():
    grade = grade_readback('{"说明":"原文提到 calibration-48217", "原始测量备注":"未记录"}')
    assert grade["text_contains_marker"] is True and grade["reports_missing"] is True
    assert grade["verbatim_correct"] is None
    assert grade_readback('{"verbatim":"calibration-48217"}')["verbatim_correct"] is True


def test_money_preflight_stops_before_request_and_before_started(tmp_path):
    events = store(tmp_path)
    called = []
    with pytest.raises(ApiBudgetExceeded):
        ModelCallRecorder(events).invoke(
            call=lambda: called.append(True), messages=[HumanMessage(content="task")],
            thread_id="t", role="primary", stage="test", epoch=0, model_name="deepseek-flash",
            max_output=100, budget=ApiBudget(events, "t", limit_cny="0.000001"),
        )
    assert called == [] and list(events.iter_events("t")) == []


def test_failure_to_write_cancelled_record_does_not_swallow_manual_stop(tmp_path, monkeypatch):
    events = store(tmp_path)
    original = events.append
    def append(**kwargs):
        if kwargs["event_type"] == EventType.MODEL_CALL_FINISHED:
            raise OSError("local write failure")
        return original(**kwargs)
    monkeypatch.setattr(events, "append", append)
    def stop():
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        ModelCallRecorder(events).invoke(call=stop, messages=[HumanMessage(content="task")], thread_id="t",
            role="secondary", stage="compression", epoch=0, model_name="deepseek-flash", max_output=100,
            budget=ApiBudget(events, "t"))
    assert ApiBudget(events, "t").ledger()[0] > 0
