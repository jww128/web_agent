import pytest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.execution import compile_from_entry, resume_thread
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node, wrap_runnable_node
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.runtime.snapshots.review import snapshot_review_lines
from web_agent.domain.state import State, make_initial_state
from web_agent.runtime.state_projector import StateProjector


def make_runtime(tmp_path):
    events = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    checkpoints = CheckpointStore(events)
    snapshots = ContextSnapshotStore(events.blob_store)
    persistence = NodePersistence(
        event_bridge=NodeOutputRecorder(EventRecorder(events)),
        state_projector=StateProjector(),
        checkpoint_store=checkpoints,
        context_snapshots=snapshots,
    )
    loader = RecoveryLoader(
        checkpoint_store=checkpoints,
        message_rebuilder=MessageRebuilder(events),
        context_snapshots=snapshots,
    )
    return events, checkpoints, persistence, loader


def make_state():
    return make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[SystemMessage(id="system-1", content="系统提示")],
    )


def make_graph(persistence, calls, *, entry_node, fail=False):
    """用真实 LangGraph 和持久化包装器运行两个本地节点。"""

    def recon(state):
        calls.append("recon")
        return {
            "messages": [SystemMessage(content="侦察完成")],
            "findings": [{"summary": "recon"}],
            "recon_iteration": state["recon_iteration"] + 1,
        }

    def exploit(state):
        calls.append("exploit")
        if fail:
            raise RuntimeError("simulated interruption")
        return {
            "messages": [AIMessage(content="执行完成")],
            "findings": [{"summary": "exploit"}],
            "success": True,
            "exploit_iteration": state["exploit_iteration"] + 1,
        }

    builder = StateGraph(State)
    builder.add_node(
        "recon",
        wrap_function_node(
            node_name="recon",
            node=recon,
            persistence=persistence,
            next_node_resolver=fixed_next_node("exploit"),
        ),
    )
    builder.add_node(
        "exploit",
        wrap_function_node(
            node_name="exploit",
            node=exploit,
            persistence=persistence,
            next_node_resolver=fixed_next_node(None),
        ),
    )
    builder.add_edge("recon", "exploit")
    builder.add_edge("exploit", END)
    return compile_from_entry(builder, entry_node=entry_node)


def test_resume_starts_after_last_committed_node(tmp_path):
    _, checkpoints, persistence, _ = make_runtime(tmp_path)
    calls = []
    state = make_state()
    for message in state["messages"]:
        persistence.event_bridge.recorder.record_message(
            thread_id="thread-1", message=message
        )

    graph = make_graph(persistence, calls, entry_node="recon", fail=True)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        graph.invoke(
            state, config={"configurable": {"thread_id": "thread-1"}}
        )

    saved = checkpoints.load_latest(thread_id="thread-1")
    assert saved is not None
    assert saved.next_node == "exploit"

    # 重新创建存储、加载器和图，模拟进程重启后不再有旧的内存状态。
    _, reopened_checkpoints, reopened_persistence, loader = make_runtime(tmp_path)
    result = resume_thread(
        thread_id="thread-1",
        loader=loader,
        # Python 语法：lambda 闭包捕获重新创建的持久化对象和调用记录。
        graph_factory=lambda node: make_graph(
            reopened_persistence, calls, entry_node=node
        ),
    )

    # 已提交的 recon 仅运行一次；第一次未提交的 exploit 会重试。
    assert calls == ["recon", "exploit", "exploit"]
    assert result["success"] is True
    assert result["recon_iteration"] == 1
    assert result["exploit_iteration"] == 1
    assert result["findings"] == [
        {"summary": "recon"},
        {"summary": "exploit"},
    ]
    assert len(result["messages"]) == 3
    latest = reopened_checkpoints.load_latest(thread_id="thread-1")
    assert latest is not None
    assert latest.next_node is None


def test_finished_checkpoint_does_not_build_graph(tmp_path):
    events, checkpoints, persistence, loader = make_runtime(tmp_path)
    state = make_state()
    state["success"] = True
    saved = checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="finished",
        state=state,
        next_node=None,
        context_ref=persistence.context_snapshots.save(messages=state["messages"]),
    )

    def forbidden_factory(node):
        raise AssertionError("finished task must not build a graph")

    result = resume_thread(
        thread_id="thread-1", loader=loader, graph_factory=forbidden_factory
    )

    assert result["success"] is True
    assert [event.event_id for event in events.iter_events("thread-1")] == [
        saved.event_id
    ]


@pytest.mark.parametrize("next_node", ["review", None])
def test_resume_completes_interrupted_round_snapshot(tmp_path, monkeypatch, next_node):
    events, checkpoints, persistence, loader = make_runtime(tmp_path)
    state = make_initial_state(
        target="fixture", goal="Review sample records",
        messages=[SystemMessage(id="fixture-system", content="Local fixture")],
    )
    state["tier"] = 1
    state["success"] = next_node is None
    append = events.append

    def interrupt_snapshot(**kwargs):
        if kwargs["event_type"] == EventType.ROUND_SNAPSHOT:
            raise RuntimeError("interrupted before round snapshot")
        return append(**kwargs)

    checkpoint = checkpoints.save(
        thread_id="fixture", checkpoint_key="round-1", state=state, next_node=next_node,
        context_ref=persistence.context_snapshots.save(messages=state["messages"]),
        round_snapshot_pending=True,
    )
    with monkeypatch.context() as patch:
        patch.setattr(events, "append", interrupt_snapshot)
        with pytest.raises(RuntimeError, match="interrupted before round snapshot"):
            checkpoints.ensure_round_snapshot(thread_id="fixture", checkpoint_event_id=checkpoint.event_id)

    assert [event.event_type for event in events.iter_events("fixture")] == [EventType.CHECKPOINT]
    calls = []

    def graph_factory(entry_node):
        assert entry_node == next_node == "review"
        assert list(events.iter_events("fixture"))[-1].event_type == EventType.ROUND_SNAPSHOT
        calls.append(entry_node)
        return ObservationGraph()

    class ObservationGraph:
        def invoke(self, state, config):
            return state

    for _ in range(2):
        restored = resume_thread(thread_id="fixture", loader=loader, graph_factory=graph_factory)
        assert restored["tier"] == 1 and restored["success"] == state["success"]

    assert calls == (["review", "review"] if next_node else [])
    stored = list(events.iter_events("fixture"))
    assert [event.event_type for event in stored] == [EventType.CHECKPOINT, EventType.ROUND_SNAPSHOT]
    assert events.load_content(stored[-1])["checkpoint_event_id"] == stored[0].event_id


def test_round_review_uses_only_committed_facts_after_repeated_recovery(tmp_path, monkeypatch):
    events, checkpoints, persistence, _ = make_runtime(tmp_path)
    thread_id = "sample-import"
    messages = [
        SystemMessage(id="fixture-system", content="Review sample import records."),
        HumanMessage(id="fixture-task", content="The verified sample contains 12 rows."),
    ]
    evidence, *_ = persistence.event_bridge.recorder.record_message(thread_id=thread_id, message=messages[1])
    fact = {
        "id": "sample-count", "kind": "verified", "summary": "sample rows = 12", "source": "human",
        "evidence_refs": [evidence.event_id], "confidence": 1.0, "stage": "fixture",
        "created_at": evidence.created_at, "supersedes": [],
    }
    state = make_initial_state(target="sample", goal="Review sample records", messages=messages)
    state.update(tier=1, fact_scan_status="scanned", facts={fact["id"]: fact})

    first = checkpoints.save(
        thread_id=thread_id, checkpoint_key="round-1", state=state, next_node="observe",
        context_ref=persistence.context_snapshots.save(messages=state["messages"]), round_snapshot_pending=True,
    )
    checkpoints.ensure_round_snapshot(thread_id=thread_id, checkpoint_event_id=first.event_id)
    state = {**state, "tier": 2, "messages": [
        *messages, AIMessage(id="fixture-repeat", content="The verified count is still 12."),
    ]}
    second = checkpoints.save(
        thread_id=thread_id, checkpoint_key="round-2", state=state, next_node=None,
        context_ref=persistence.context_snapshots.save(messages=state["messages"]), round_snapshot_pending=True,
    )

    append = events.append

    def fail_checkpoint(**kwargs):
        if kwargs["event_type"] == EventType.CHECKPOINT:
            raise OSError("fixture round commit failed")
        return append(**kwargs)

    candidate = {**fact, "id": "uncommitted-count", "summary": "sample rows = 20", "supersedes": [fact["id"]]}
    with monkeypatch.context() as patch:
        patch.setattr(events, "append", fail_checkpoint)
        with pytest.raises(OSError, match="fixture round commit failed"):
            persistence.commit(
                thread_id=thread_id, node_name="observe", state_before=state,
                update={"tier": 3, "facts": {candidate["id"]: candidate}, "messages": [
                    AIMessage(id="fixture-uncommitted", content="A correction is waiting to be committed."),
                ]},
                next_node_resolver=fixed_next_node(None), round_snapshot_pending=True,
            )
    assert any(
        event.event_type == EventType.MESSAGE_SNAPSHOT and event.sequence > second.sequence
        for event in events.iter_events(thread_id)
    )

    def forbidden_factory(entry):
        pytest.fail(f"completed fixture attempted to enter {entry}")

    for _ in range(2):
        events, checkpoints, _, loader = make_runtime(tmp_path)
        restored = resume_thread(thread_id=thread_id, loader=loader, graph_factory=forbidden_factory)
        assert checkpoints.load_latest(thread_id=thread_id).event_id == second.event_id
        assert restored["tier"] == 2
        assert restored["messages"] == state["messages"]
        assert restored["facts"] == {fact["id"]: fact}

    snapshots = [event for event in events.iter_events(thread_id) if event.event_type == EventType.ROUND_SNAPSHOT]
    assert [events.load_content(event)["round"] for event in snapshots] == [1, 2]
    assert events.load_content(snapshots[1])["checkpoint_event_id"] == second.event_id
    report = snapshot_review_lines(events, thread_id)
    assert [line for line in report if line.startswith("事实 ·")] == [
        "事实 · 当前 1 条 · 从此轮建立比较基线",
        "事实 · 有效 1 条 · 新增 0 条 · 连续 1 大轮无新增",
    ]


def test_missing_checkpoint_raises(tmp_path):
    events, _, _, loader = make_runtime(tmp_path)

    def forbidden_factory(node):
        raise AssertionError("missing task must not build a graph")

    with pytest.raises(LookupError, match="checkpoint not found"):
        resume_thread(
            thread_id="missing", loader=loader, graph_factory=forbidden_factory
        )
    assert list(events.iter_events("missing")) == []


@pytest.mark.parametrize("entry_node", ["missing", START, END])
def test_invalid_entry_is_rejected(entry_node):
    builder = StateGraph(State)
    builder.add_node("work", lambda state: {})
    builder.add_edge("work", END)
    original_edges = set(builder.edges)

    with pytest.raises(ValueError, match="unknown entry node"):
        compile_from_entry(builder, entry_node=entry_node)
    assert builder.edges == original_edges


def test_reusing_same_graph_does_not_accumulate_input():
    builder = StateGraph(State)
    builder.add_node(
        "work", lambda state: {"findings": [{"summary": "this run"}]}
    )
    builder.add_edge("work", END)
    graph = compile_from_entry(builder, entry_node="work")
    initial = make_state()
    initial["findings"] = [{"summary": "saved"}]
    config = {"configurable": {"thread_id": "same-thread"}}

    first = graph.invoke(initial, config=config)
    second = graph.invoke(initial, config=config)

    expected = [{"summary": "saved"}, {"summary": "this run"}]
    assert first["findings"] == expected
    assert second["findings"] == expected
    assert initial["findings"] == [{"summary": "saved"}]


@pytest.mark.parametrize("route_kind", ["edge", "conditional"])
def test_existing_start_route_is_rejected(route_kind):
    builder = StateGraph(State)
    builder.add_node("work", lambda state: {})
    builder.add_edge("work", END)
    if route_kind == "edge":
        builder.add_edge(START, "work")
    else:
        builder.add_conditional_edges(
            START, lambda state: "work", {"work": "work"}
        )

    with pytest.raises(ValueError, match="already has a START route"):
        compile_from_entry(builder, entry_node="work")


def test_missing_context_prevents_graph_construction(tmp_path):
    _, checkpoints, _, loader = make_runtime(tmp_path)
    checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="legacy",
        state=make_state(),
        next_node="recon",
    )

    def forbidden_factory(node):
        raise AssertionError("missing context must prevent graph construction")

    with pytest.raises(ValueError, match="no context_ref"):
        resume_thread(
            thread_id="thread-1", loader=loader, graph_factory=forbidden_factory
        )


def test_unknown_checkpoint_node_does_not_execute(tmp_path):
    _, checkpoints, persistence, loader = make_runtime(tmp_path)
    state = make_state()
    saved = checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="unknown-node",
        state=state,
        next_node="missing",
        context_ref=persistence.context_snapshots.save(messages=state["messages"]),
    )
    calls = []

    with pytest.raises(ValueError, match="unknown entry node"):
        resume_thread(
            thread_id="thread-1",
            loader=loader,
            graph_factory=lambda node: make_graph(
                persistence, calls, entry_node=node
            ),
        )

    assert calls == []
    latest = checkpoints.load_latest(thread_id="thread-1")
    assert latest is not None
    assert latest.event_id == saved.event_id


def test_resume_at_tool_node_preserves_tool_call_link(tmp_path):
    _, checkpoints, persistence, loader = make_runtime(tmp_path)
    calls = []

    @tool
    def local_echo(value: str) -> str:
        """Return the input using a local deterministic tool."""
        calls.append(value)
        return value

    state = make_state()
    state["messages"].append(
        AIMessage(
            id="pending-ai",
            content="",
            tool_calls=[
                {
                    "name": "local_echo",
                    "args": {"value": "hello"},
                    "id": "call-local",
                    "type": "tool_call",
                }
            ],
        )
    )
    for message in state["messages"]:
        persistence.event_bridge.recorder.record_message(
            thread_id="thread-1", message=message
        )
    checkpoints.save(
        thread_id="thread-1",
        checkpoint_key="waiting-for-tool",
        state=state,
        next_node="tool",
        context_ref=persistence.context_snapshots.save(messages=state["messages"]),
    )

    def graph_factory(entry_node):
        builder = StateGraph(State)
        builder.add_node(
            "tool",
            wrap_runnable_node(
                node_name="tool",
                node=ToolNode([local_echo]),
                persistence=persistence,
                next_node_resolver=fixed_next_node(None),
            ),
        )
        builder.add_edge("tool", END)
        return compile_from_entry(builder, entry_node=entry_node)

    result = resume_thread(
        thread_id="thread-1", loader=loader, graph_factory=graph_factory
    )

    assert calls == ["hello"]
    tool_result = result["messages"][-1]
    assert isinstance(tool_result, ToolMessage)
    assert tool_result.tool_call_id == "call-local"
    assert tool_result.content == "hello"
    view = loader.load_latest(thread_id="thread-1")
    assert view is not None
    assert view.next_node is None
    assert view.to_state()["messages"][-1].tool_call_id == "call-local"
