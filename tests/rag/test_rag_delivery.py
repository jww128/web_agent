from web_agent.app import bootstrap
"""Real CLI/factory with synthetic state, services and transport; all external I/O blocked."""

import json
import os
from types import SimpleNamespace

import dotenv
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from web_agent.workflow import graph as workflow
from web_agent.app import cli as cli
from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.rag.client import RagQueryResult
from web_agent.observability.rag_console import RagConsole
from web_agent.rag.runtime import RagPolicy, RagRuntime
from web_agent.tests.support.context_runtime import Summarizer
from web_agent.tests.support.rag_client import card
from web_agent.tests.support.rag_graph import CONFIG
from web_agent.tests.support.rag_graph import Model
from web_agent.tests.support.rag_graph import call
from web_agent.tests.support.rag_graph import fixture_count
from web_agent.tests.support.rag_graph import state
from web_agent.tests.support.rag_store import Client
from web_agent.tests.support.rag_store import Harness
from web_agent.tests.support.rag_store import active_selection


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("delivery check attempted external I/O or interactive input")
    monkeypatch.setattr("socket.create_connection", unexpected)
    monkeypatch.setattr("socket.socket.connect", unexpected)
    monkeypatch.setattr("socket.getaddrinfo", unexpected)
    monkeypatch.setattr("builtins.input", unexpected)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda **kwargs: False)
    for name in list(os.environ):
        if name.startswith(("WEB_AGENT_RAG_", "CONTEXT_", "SUMMARY_MAX_", "COMPRESSION_")) or name == "WEB_AGENT_FACT_FIELDS":
            monkeypatch.delenv(name)
    for key, value in {"WEB_AGENT_RAG_ENABLED": "true", "CONTEXT_WINDOW": "1000000",
                       "CONTEXT_OUTPUT_RESERVE": "1000", "WEB_AGENT_FACT_FIELDS": '{"fixture_count":["rows"]}'}.items():
        monkeypatch.setenv(key, value)


def inject_entry(monkeypatch, model, *, hits=None, result=None):
    clients, configured = [], []

    def client(settings):
        value = Client(*(hits or (card(),)), result=result, settings=settings)
        clients.append(value)
        return value

    def services(settings):
        configured.append(settings)
        return SimpleNamespace(model=model, summarizer=Summarizer(), recon_tools=[fixture_count], exploit_tools=[])

    monkeypatch.setattr(bootstrap, "RagClient", client)
    monkeypatch.setattr(bootstrap, "load_services", services)
    monkeypatch.setattr(cli, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="t")))
    monkeypatch.setattr(cli, "_make_initial_state", lambda **kwargs: state())
    return clients, configured


def test_cli_continuous_rag_flow_reopens_completed_pages_and_finishes(tmp_path, monkeypatch, capsys):
    events = EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))
    archive = _HistoryArchiveStore(events).archive(thread_id="t", archive_key="ordinary", keep_recent=0,
        messages=[*state()["messages"], HumanMessage(id="ordinary", content="SYNTHETIC_ORDINARY_BODY")])
    ordinary = {"archive_event_id": archive.event_id, "message_id": "ordinary"}
    long_card = card(Situation="SITUATION_PRIVATE_MARKER_5A5", Action="READ_MARKER_5A5" + "a" * 7000 + "TAIL_MARKER_5A5" + "b" * 7000)
    original_verify = workflow.verify_node

    def verify(value):
        return {"success": True, "tier": value["tier"] + 1} if value["messages"][-1].content == "FIXTURE_DONE" else original_verify(value)

    monkeypatch.setattr(workflow, "verify_node", verify)

    def review(messages, names):
        candidate = next(json.loads(m.content) for m in messages if m.additional_kwargs.get("rag_kind") == "candidate")
        assert len(candidate["hits"]) == 1 and "READ_MARKER_5A5" not in str([m.content for m in messages])
        return AIMessage(content='{"review":"Record reviewed","knowledge_selection":["K1","K99"]}')

    def next_recon(messages, names):
        assert "READ_MARKER_5A5" not in str([m.content for m in messages])
        return AIMessage(content="Sample ready again")

    def query(messages, names):
        body = str([m.content for m in messages])
        assert "READ_MARKER_5A5" in body and "TAIL_MARKER_5A5" not in body
        return AIMessage(content="Query sample", tool_calls=[call("knowledge_retrieve", "q1", {"query": "QUERY_PRIVATE_MARKER_5A5"})])

    def read(messages, names):
        continuation = next(json.loads(m.content.split("\n", 1)[1]) for m in messages if m.content.startswith("[已读知识的继续读取入口]"))[0]
        return AIMessage(content="Read two pages", tool_calls=[
            call("read_history", "page-2", {**continuation["reference"], "cursor": continuation["next_cursor"]}),
            call("read_history", "ordinary-read", ordinary)])

    def resumed(messages, names):
        body = str([m.content for m in messages])
        assert "TAIL_MARKER_5A5" in body and "SYNTHETIC_ORDINARY_BODY" in body
        return AIMessage(content='{"plan":"Review sample records"}')

    plan = AIMessage(content='{"plan":"Review sample records"}')
    model = Model([AIMessage(content="Read count", tool_calls=[call("fixture_count", "count-1", {})]),
        AIMessage(content="Sample ready"), plan, plan, AIMessage(content="Sample checked"),
        AIMessage(content='{"progress":false,"reason":"Synthetic review","fact_ids":[]}'),
        review, next_recon, query, read, resumed, plan, AIMessage(content="FIXTURE_DONE")])
    clients, _ = inject_entry(monkeypatch, model, hits=[long_card])
    save = CheckpointStore.save

    def interrupted(self, *args, **kwargs):
        if kwargs["checkpoint_key"].startswith("node:analyze_tool:") and self.event_store.get_by_dedupe_key(
                thread_id="t", dedupe_key="tool-result:page-2") is not None:
            raise OSError("synthetic page commit interruption")
        return save(self, *args, **kwargs)

    monkeypatch.setattr(CheckpointStore, "save", interrupted)
    assert cli.main(["sample", "--tip", "neutral"], runtime_directory=tmp_path) == 1
    first = capsys.readouterr()
    assert "synthetic page commit interruption" in first.err
    assert "知识选择 · 有效 1 · 无效 1 · 本次展示 1" in first.out and "知识正文准备 · 完整 0 · 首屏 1" in first.out
    assert "知识分页 · 完成" not in first.out
    monkeypatch.setattr(CheckpointStore, "save", save)
    assert cli.main(["--resume", "t"], runtime_directory=tmp_path) == 0
    output = capsys.readouterr().out
    assert any(line.startswith("知识分页 · 完成 · 后续页") and "恢复复用已记录结果" in line
               for line in output.splitlines())
    assert "普通历史分页 · 完成 · 首页 · 恢复复用已记录结果" in output
    restored = Harness(tmp_path, thread="t").state
    assert restored["success"] and len(restored["facts"]) == 1
    quota = restored["rag_control"]["quota"]
    assert quota["query"] == ["q1"] and quota["knowledge"] == ["page-2"] and quota["history"] == ["ordinary-read"]
    assert sum(len(c.calls) for c in clients) == 2
    summaries = "\n".join(line for line in (first.out + output).splitlines() if line.startswith("知识") or line.startswith("普通历史分页"))
    assert all(marker not in summaries for marker in ("QUERY_PRIVATE_MARKER_5A5", "SITUATION_PRIVATE_MARKER_5A5", "TAIL_MARKER_5A5"))
    before = len(list(events.iter_events("t")))
    monkeypatch.setattr(cli, "_build_graph", lambda **kwargs: pytest.fail("finished task must not build graph"))
    assert cli.main(["--resume", "t"], runtime_directory=tmp_path) == 0
    assert len(list(events.iter_events("t"))) == before


@pytest.mark.parametrize("stage", ["rag_prepare", "rag_select", "rag_material"])
def test_actual_factory_rag_recovery_entries_reuse_records_after_commit_failure(tmp_path, monkeypatch, capsys, stage):
    h = Harness(tmp_path, thread="t")
    client = Client()
    runtime = RagRuntime(h.events, client, RagPolicy())
    h.commit({"round_progress": {"review_pending": True}}, "review-pending")
    if stage != "rag_prepare":
        h.commit(runtime.automatic(h.state, "t", h.checkpoint.event_id), "automatic")
        h.commit({"messages": [AIMessage(id="review", content='{"knowledge_selection":["K1"]}')]}, "review")
    if stage == "rag_material":
        h.commit(runtime.select(h.state, "t", h.checkpoint.event_id), "selected")
        h.commit({"round_progress": {}}, "review-finished")
    h.persistence.commit(thread_id="t", node_name="fixture:entry", state_before=h.state, update={},
                         next_node_resolver=fixed_next_node(stage))
    clients, configured = inject_entry(monkeypatch, Model([KeyboardInterrupt()]))
    save = CheckpointStore.save

    def interrupted(self, *args, **kwargs):
        if kwargs["checkpoint_key"].startswith("node:" + stage + ":"):
            raise OSError("synthetic RAG commit interruption")
        return save(self, *args, **kwargs)

    monkeypatch.setattr(CheckpointStore, "save", interrupted)
    assert cli.main(["--resume", "t"], runtime_directory=tmp_path) == 1
    first = capsys.readouterr()
    label = {"rag_prepare": "知识自动召回", "rag_select": "知识选择", "rag_material": "知识正文准备"}[stage]
    assert label not in first.out and "synthetic RAG commit interruption" in first.err
    monkeypatch.setattr(CheckpointStore, "save", save)
    assert cli.main(["--resume", "t"], runtime_directory=tmp_path) == 130
    output = capsys.readouterr().out
    assert label in output and "恢复复用已记录结果" in output
    assert len(client.calls) + sum(len(c.calls) for c in clients) == 1 and len(configured) == 2


@pytest.mark.parametrize("enabled", [True, False])
def test_factory_loads_sample_environment_and_disabled_mode_never_constructs_client(tmp_path, monkeypatch, capsys, enabled):
    h = Harness(tmp_path, thread="t")
    loaded = []
    monkeypatch.setenv("WEB_AGENT_RAG_ENABLED", str(enabled).lower())
    monkeypatch.setenv("WEB_AGENT_RAG_QUERY_LIMIT", "0")
    monkeypatch.setenv("WEB_AGENT_RAG_READ_LIMIT", "1")
    monkeypatch.setenv("WEB_AGENT_RAG_ENDPOINT", "http://127.0.0.1:19091/query")
    monkeypatch.setattr(dotenv, "load_dotenv", lambda **kwargs: loaded.append(True))
    clients, configured = inject_entry(monkeypatch, Model([KeyboardInterrupt()]))
    graph = cli._build_graph(persistence=h.persistence, entry_node="analyze")
    with pytest.raises(KeyboardInterrupt):
        graph.invoke(h.state, CONFIG)
    assert loaded == [True] and configured[0].window == 1000000
    assert len(clients) == int(enabled)
    if enabled:
        assert clients[0].settings.endpoint == "http://127.0.0.1:19091/query"
    assert ("RAG · 已启用" if enabled else "RAG · 未启用") in capsys.readouterr().out


@pytest.mark.parametrize("result, status, error", [
    (RagQueryResult("empty"), "空命中", None),
    (RagQueryResult("error", error_kind="timeout"), "失败降级", "timeout"),
    (RagQueryResult("error", error_kind="endpoint_not_found"), "失败降级", "endpoint_not_found"),
])
def test_committed_automatic_result_reports_bounded_failure_without_content(tmp_path, capsys, result, status, error):
    h = Harness(tmp_path, thread="t")
    client = Client(result=result)
    runtime = RagRuntime(h.events, client, RagPolicy())
    console = RagConsole(h.events, runtime)
    mark = console.begin("t")
    update = runtime.automatic(h.state, "t", h.checkpoint.event_id)
    h.commit(update, "automatic")
    console.automatic("t", h.state, mark)
    output = capsys.readouterr().out
    assert status in output and "本次处理" in output and "剩余额度" in output
    if error:
        assert "错误 " + error in output


def test_unknown_request_is_reported_without_replay(tmp_path, capsys):
    h = Harness(tmp_path, thread="t")
    runtime = RagRuntime(h.events, Client(error=OSError("synthetic interruption")), RagPolicy())
    with pytest.raises(OSError):
        runtime.automatic(h.state, "t", h.checkpoint.event_id)
    unused = Client(error=AssertionError("must not replay"))
    runtime = RagRuntime(h.events, unused, RagPolicy())
    console = RagConsole(h.events, runtime)
    mark = console.begin("t")
    update = runtime.automatic(h.state, "t", h.checkpoint.event_id)
    h.commit(update, "unknown")
    console.automatic("t", h.state, mark)
    assert "结果未知，未重放" in capsys.readouterr().out and unused.calls == []


def test_untrusted_error_text_is_not_printed(tmp_path, capsys):
    h = Harness(tmp_path, thread="t")
    client = Client(result=RagQueryResult("error", error_kind="PRIVATE_ERROR_TEXT_5A5\nforged"))
    runtime = RagRuntime(h.events, client, RagPolicy())
    console = RagConsole(h.events, runtime)
    mark = console.begin("t")
    h.commit(runtime.automatic(h.state, "t", h.checkpoint.event_id), "untrusted-error")
    console.automatic("t", h.state, mark)
    output = capsys.readouterr().out
    assert "unclassified_error" in output and "PRIVATE_ERROR_TEXT_5A5" not in output and "forged" not in output


def test_insufficient_query_context_reports_skip_without_client_call(tmp_path, capsys):
    h = Harness(tmp_path, thread="t")
    # Facts updates merge; an independent empty checkpoint is needed for this scenario.
    h.persistence.commit(thread_id="t", node_name="fixture:empty-input", state_before=state(), update={},
                         next_node_resolver=fixed_next_node("rag_prepare"))
    assert h.state["facts"] == {}
    client = Client(error=AssertionError("insufficient input must not query"))
    runtime = RagRuntime(h.events, client, RagPolicy())
    console = RagConsole(h.events, runtime)
    mark = console.begin("t")
    h.commit(runtime.automatic(h.state, "t", h.checkpoint.event_id), "insufficient")
    console.automatic("t", h.state, mark)
    assert "输入不足" in capsys.readouterr().out and client.calls == []


def test_reentering_prepared_material_without_work_does_not_report_old_success(tmp_path, monkeypatch, capsys):
    h = Harness(tmp_path, thread="t")
    client = Client()
    active_selection(h, client)
    runtime = RagRuntime(h.events, client, RagPolicy())
    h.commit(runtime.prepare(h.state, "t", h.checkpoint.event_id), "material")
    h.persistence.commit(thread_id="t", node_name="fixture:reentry", state_before=h.state, update={},
                         next_node_resolver=fixed_next_node("rag_material"))
    clients, _ = inject_entry(monkeypatch, Model([KeyboardInterrupt()]))
    assert cli.main(["--resume", "t"], runtime_directory=tmp_path) == 130
    assert "知识正文准备" not in capsys.readouterr().out
    assert len(client.calls) == 1 and all(c.calls == [] for c in clients)
