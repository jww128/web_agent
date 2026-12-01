"""Contract checks with synthetic cards and a transport that never uses sockets."""

import io
import json
from copy import deepcopy
from dataclasses import replace
from urllib.error import HTTPError, URLError

import pytest

from web_agent.rag import client as module
from web_agent.rag.client import (
    LIBRARY, RagClient, RagHttpResponse, RagSettings, UrllibRagTransport,
)
from web_agent.rag.query import build_rag_query


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("this test must not connect or resolve a host")
    monkeypatch.setattr("socket.create_connection", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)
    monkeypatch.setattr("socket.getaddrinfo", unexpected)


def card(**updates):
    result = {
        "score": 0.75, "id": "sample.record.count", "identity_hash": "a" * 64,
        "source_ref": "knowledge/example.md", "source_type": "file",
        "source_ranges": [[1, 3], [8, 9]], "line_basis": "markdown_1based",
        "category": "unknown", "topic_tags": [], "environment_tags": [], "inferred_fields": [],
        "situation_hash": "b" * 64, "record_hash": "c" * 64, "schema_version": "local-meta/v1",
        "Situation": "本地记录对象；已完成读取；计数字段存在且值为12；完整性尚未确认。",
        "Action": "核对本地记录数量。", "Expected": [{"when": "缺少计数字段", "handle": "保留未知状态"}],
        "Next_State": {"success": "记录数核对完成", "failure": "完整性仍未知"},
    }
    result.update(updates)
    return result


def response(hits=None, **updates):
    data = {"library": LIBRARY, "hits": [card()] if hits is None else hits}
    data.update(updates)
    return RagHttpResponse(200, json.dumps(data, ensure_ascii=False).encode("utf-8"))


class Transport:
    def __init__(self, result=None, error=None):
        self.result = response() if result is None else result
        self.error = error
        self.calls = []

    def post(self, url, body, *, timeout, max_bytes):
        self.calls.append((url, body, timeout, max_bytes))
        if self.error:
            raise self.error
        return self.result


def client(result=None, error=None, **settings):
    transport = Transport(result, error)
    return RagClient(RagSettings(enabled=True, **settings), transport), transport


def test_configuration_and_construction_do_not_contact_services():
    transport = Transport()
    settings = RagSettings.from_environment({})
    disabled = RagClient(settings, transport)
    assert not settings.enabled and settings.query_max_chars == 1000
    assert disabled.query("sample").status == "disabled"
    assert transport.calls == []
    enabled = RagSettings.from_environment({"WEB_AGENT_RAG_ENABLED": "true",
                                           "WEB_AGENT_RAG_QUERY_MAX_CHARS": "1500",
                                           "WEB_AGENT_RAG_CATEGORY": " unknown "})
    assert enabled.enabled and enabled.query_max_chars == 1500 and enabled.category == "unknown"


@pytest.mark.parametrize("setting", [
    {"enabled": 1}, {"endpoint": 42}, {"endpoint": "http://[broken/query"},
    {"endpoint": "https://127.0.0.1:8091/query"},
    {"endpoint": "http://example.invalid/query"}, {"endpoint": "http://127.0.0.1/other"},
    {"endpoint": "http://user:secret@127.0.0.1/query"}, {"endpoint": "http://127.0.0.1/query?x=1"},
    {"endpoint": "http://127.0.0.1:99999/query"}, {"timeout_seconds": 0},
    {"timeout_seconds": float("inf")}, {"timeout_seconds": True},
    {"response_max_bytes": 0}, {"response_max_bytes": True},
    {"query_max_chars": 99}, {"query_max_chars": 4001}, {"query_max_chars": True}, {"category": " "},
])
def test_configuration_rejects_invalid_values_without_io(setting):
    with pytest.raises(ValueError):
        RagSettings(**setting)


@pytest.mark.parametrize("values", [
    {"WEB_AGENT_RAG_ENABLED": "maybe"}, {"WEB_AGENT_RAG_TIMEOUT_SECONDS": "private_timeout_value_5a1"},
    {"WEB_AGENT_RAG_RESPONSE_MAX_BYTES": "1.2"}, {"WEB_AGENT_RAG_QUERY_MAX_CHARS": "false"},
])
def test_environment_errors_do_not_echo_values(values):
    with pytest.raises(ValueError) as error:
        RagSettings.from_environment(values)
    assert all(value not in str(error.value) for value in values.values())


def test_request_mapping_and_full_card_preservation():
    original = card(Situation="本地记录已读；字段缺口待确认。" * 600)
    retrieval, transport = client(response([original]))
    result = retrieval.query("已有观察：记录数为12。", limit=5)
    assert result.status == "ready" and result.hits == (original,)
    url, body, timeout, cap = transport.calls[0]
    assert url == "http://127.0.0.1:8091/query" and timeout == 65 and cap == 2 * 1024 * 1024
    assert json.loads(body) == {"query": "已有观察：记录数为12。", "limit": 5}
    assert len(result.hits[0]["Situation"].encode("utf-8")) > 8192
    assert result.hits[0]["source_ranges"] == [[1, 3], [8, 9]]


def test_configured_category_and_explicit_override():
    retrieval, transport = client(category="unknown")
    retrieval.query("sample")
    retrieval.query("sample", category="misc")
    assert [json.loads(call[1])["category"] for call in transport.calls] == ["unknown", "misc"]


@pytest.mark.parametrize("query,limit,category", [
    ("", 3, None), (" ", 3, None), (None, 3, None), ("x" * 1001, 3, None),
    ("sample", 0, None), ("sample", 6, None), ("sample", True, None),
    ("sample", 3, " "), ("sample", 3, []), ("\ud800", 3, None),
])
def test_invalid_request_does_not_call_transport(query, limit, category):
    retrieval, transport = client()
    assert retrieval.query(query, limit, category).error_kind == "invalid_argument"
    assert transport.calls == []


def test_request_counts_actual_encoded_bytes_and_character_boundary():
    retrieval, transport = client(query_max_chars=4000)
    assert retrieval.query("观" * 4000).status == "ready"
    assert len(transport.calls[0][1]) < 16000
    assert retrieval.query("\x00" * 4000).error_kind == "invalid_argument"
    assert len(transport.calls) == 1


@pytest.mark.parametrize("status,kind", [(400, "invalid_argument"), (404, "endpoint_not_found"),
                                        (502, "service_unavailable"), (500, "http_error"), (302, "http_error")])
def test_http_errors_are_classified_without_returning_server_body(status, kind):
    retrieval, transport = client(RagHttpResponse(status, b"synthetic private diagnostic"))
    result = retrieval.query("sample")
    assert result.error_kind == kind and result.http_status == status and not result.hits
    assert "private" not in repr(result) and len(transport.calls) == 1


@pytest.mark.parametrize("error,kind", [
    (TimeoutError("synthetic detail"), "timeout"), (URLError(TimeoutError()), "timeout"),
    (URLError("synthetic detail"), "service_unavailable"), (ConnectionError(), "service_unavailable"),
])
def test_transport_failures_are_not_retried(error, kind):
    retrieval, transport = client(error=error)
    assert retrieval.query("sample").error_kind == kind
    assert len(transport.calls) == 1


def test_transport_programming_error_propagates():
    retrieval, _ = client(error=RuntimeError("synthetic adapter bug"))
    with pytest.raises(RuntimeError, match="adapter bug"):
        retrieval.query("sample")


@pytest.mark.parametrize("body", [b"{", b"\xff", b"[]", b'{"library":"wrong","hits":[]}',
                                  b'{"library":"local_low_precision_v1","hits":{}}',
                                  b'{"library":"local_low_precision_v1","hits":[],"hits":[]}',
                                  b'{"library":"local_low_precision_v1","hits":[],"extra":NaN}'])
def test_invalid_json_and_envelopes(body):
    retrieval, _ = client(RagHttpResponse(200, body))
    assert retrieval.query("sample").error_kind == "invalid_response"


def test_response_byte_cap_accepts_exact_limit_and_rejects_one_more_byte():
    original = response()
    retrieval, _ = client(original, response_max_bytes=len(original.body))
    assert retrieval.query("sample").status == "ready"
    retrieval, _ = client(replace(original, body=original.body + b" "), response_max_bytes=len(original.body))
    assert retrieval.query("sample").error_kind == "response_too_large"


@pytest.mark.parametrize("update", [
    {"identity_hash": "wrong"}, {"schema_version": "other"}, {"Situation": " "},
    {"score": True}, {"score": float("inf")}, {"source_ranges": [[0, 1]]},
    {"source_ranges": [[1, True]]}, {"source_ranges": [[4, 2]]}, {"source_ranges": []},
    {"inferred_fields": ["unknown"]}, {"topic_tags": "sample"},
    {"Expected": [{"when": "sample"}]}, {"Next_State": {"success": 1, "failure": ""}},
])
def test_bad_record_is_not_reported_as_empty_match(update):
    retrieval, _ = client(response([card(**update)]))
    result = retrieval.query("sample")
    assert result.status == "error" and result.error_kind == "invalid_response"
    # Nonfinite JSON is rejected before record-level accounting.
    if update != {"score": float("inf")}:
        assert result.rejected_hits == 1


def test_partial_records_and_legitimate_empty_fields():
    good = card(Expected=[], Action="", Next_State={"success": "", "failure": ""}, inferred_fields=["Action"])
    retrieval, _ = client(response([good, card(identity_hash="wrong")]))
    result = retrieval.query("sample")
    assert result.status == "ready" and result.rejected_hits == 1 and result.hits == (good,)
    retrieval, _ = client(response([]))
    assert retrieval.query("sample").status == "empty"


def test_same_situation_does_not_collapse_distinct_actions_and_unknown_fields_are_ignored():
    first = card()
    second = card(identity_hash="d" * 64, record_hash="e" * 64, Action="复核本地记录字段。", extra="synthetic")
    retrieval, _ = client(response([first, second]))
    result = retrieval.query("sample")
    assert len(result.hits) == 2 and result.hits[1]["Action"] == second["Action"]
    assert "extra" not in result.hits[1]


def test_oversized_hit_count_is_a_protocol_error():
    retrieval, _ = client(response([card(), card(), card(), card()]))
    assert retrieval.query("sample", limit=3).error_kind == "invalid_response"


def test_real_transport_uses_bounded_read_and_no_redirect_or_proxy(monkeypatch):
    reads, requests = [], []

    class Reply(io.BytesIO):
        code = 200

        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    class Opener:
        def open(self, request, timeout):
            requests.append((request, timeout))
            return Reply(b"0123456789")

    def opener(*handlers):
        assert any(isinstance(item, module.ProxyHandler) and item.proxies == {} for item in handlers)
        redirect = next(item for item in handlers if isinstance(item, module._NoRedirect))
        assert redirect.redirect_request(None, None, 302, "", {}, "http://example.invalid") is None
        return Opener()

    monkeypatch.setattr(module, "build_opener", opener)
    result = UrllibRagTransport().post("http://127.0.0.1:8091/query", b"{}", timeout=65, max_bytes=5)
    assert result.body == b"012345" and reads == [6]
    assert requests[0][0].get_method() == "POST" and requests[0][1] == 65


def test_real_transport_handles_http_error_without_reopening(monkeypatch):
    class Opener:
        def open(self, request, timeout):
            raise HTTPError(request.full_url, 502, "synthetic", {}, io.BytesIO(b"bounded failure"))

    monkeypatch.setattr(module, "build_opener", lambda *handlers: Opener())
    result = UrllibRagTransport().post("http://127.0.0.1:8091/query", b"{}", timeout=65, max_bytes=6)
    assert result.status_code == 502 and result.body == b"bounded"


def fact(text, *, kind="verified", created="2026-01-01T00:00:00Z", supersedes=None):
    return {"summary": text, "kind": kind, "created_at": created, "supersedes": supersedes or []}


def test_query_uses_latest_effective_facts_and_only_selected_summary_fields_without_mutation():
    state = {"facts": {"old": fact("outdated"),
                       "new": fact("count = 12", created="2026-01-02T00:00:00Z", supersedes=["old"]),
                       "other": fact("title = sample"), "guess": fact("UNCONFIRMED", kind="hypothesis")},
             "summary": json.dumps({"target_info": "本地记录背景", "leads": "完整性待确认",
                                    "attempts": "EXCLUDED_ATTEMPT", "knowledge": "EXCLUDED_KNOWLEDGE"}),
             "messages": ["EXCLUDED_MESSAGE"], "attack_plan": "EXCLUDED_PLAN", "target": "EXCLUDED_TARGET"}
    original = deepcopy(state)
    query = build_rag_query(state)
    assert query.status == "ready" and query.fact_ids == ("new", "other")
    assert query.text == "已有观察：\ncount = 12\ntitle = sample\n\n历史背景（摘要）：\n本地记录背景\n\n待确认线索（摘要）：\n完整性待确认"
    assert "outdated" not in query.text and "UNCONFIRMED" not in query.text and "EXCLUDED" not in query.text
    assert state == original


def test_default_query_budgets_and_clipping_are_explicit():
    state = {"facts": {"large": fact("观" * 900)},
             "summary": json.dumps({"target_info": "背" * 300, "leads": "线" * 300})}
    prepared = build_rag_query(state)
    assert len(prepared.text) <= 1000 and prepared.truncated_fields == ("facts", "target_info", "leads")
    assert "观" * 599 + "…" in prepared.text
    assert "背" * 149 + "…" in prepared.text and "线" * 149 + "…" in prepared.text
    assert len(state["facts"]["large"]["summary"]) == 900


@pytest.mark.parametrize("limit", [100, 101, 200, 1000, 1500, 4000])
def test_configured_total_query_bound(limit):
    state = {"facts": {"large": fact("样" * 6000)},
             "summary": json.dumps({"target_info": "背" * 6000, "leads": "线" * 6000})}
    prepared = build_rag_query(state, RagSettings(query_max_chars=limit))
    assert prepared.status == "ready" and 0 < len(prepared.text) <= limit


@pytest.mark.parametrize("state", [{}, {"facts": []}, {"facts": {"guess": fact("sample", kind="hypothesis")}},
                                    {"summary": "{"}, {"summary": "[]"}, {"summary": {"leads": "ignored"}},
                                    {"summary": '{"knowledge":"ignored","attempts":"ignored"}'}])
def test_empty_or_unsupported_context_does_not_invent_a_query(state):
    result = build_rag_query(state)
    assert result.status == "insufficient_context" and result.text == ""


def test_summary_only_and_fact_only_queries_are_supported_and_order_is_stable():
    assert build_rag_query({"summary": '{"leads":"待核对本地记录"}'}).text == "待确认线索（摘要）：\n待核对本地记录"
    first = {"facts": {"a": fact("first"), "b": fact("second")}}
    second = {"facts": dict(reversed(list(first["facts"].items())))}
    assert build_rag_query(first) == build_rag_query(second)
    assert build_rag_query(first).fact_ids == ("b", "a")


def test_synthetic_query_to_transport_smoke():
    state = {"facts": {"record": fact("count = 12")},
             "summary": '{"target_info":"本地记录对象","leads":"完整性待确认"}'}
    prepared = build_rag_query(state)
    retrieval, transport = client()
    result = retrieval.query(prepared.text, limit=5)
    assert prepared.status == result.status == "ready"
    assert json.loads(transport.calls[0][1])["query"] == prepared.text
    assert result.hits[0]["Situation"] == card()["Situation"]
