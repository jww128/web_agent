import ast
import builtins
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from web_agent.app import cli as cli
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.execution import compile_from_entry
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.domain.state import State, make_initial_state


@pytest.fixture(autouse=True)
def prevent_external_initialization(monkeypatch):
    """本文件只验证启动流程，任何业务图导入或意外输入都会使测试失败。"""
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "web_agent.workflow.graph":
            raise AssertionError("business graph must not initialize in this test")
        return original_import(name, *args, **kwargs)

    def unexpected_input(prompt):
        raise AssertionError("unexpected interactive input")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(builtins, "input", unexpected_input)


def open_store(directory):
    return EventStore(
        database_path=directory / "events.sqlite3",
        blob_store=BlobStore(directory / "blobs"),
    )


def save_task(directory, *, next_node="recon", with_context=True):
    store = open_store(directory)
    messages = [
        SystemMessage(id="saved-system", content="saved prompt"),
        HumanMessage(id="saved-user", content="saved input"),
    ]
    recorder = EventRecorder(store)
    for message in messages:
        recorder.record_message(thread_id="task-existing", message=message)
    state = make_initial_state(
        target="saved-target", goal="complete task", messages=messages
    )
    state["success"] = next_node is None
    snapshots = ContextSnapshotStore(store.blob_store)
    CheckpointStore(store).save(
        thread_id="task-existing",
        checkpoint_key="saved",
        state=state,
        next_node=next_node,
        context_ref=snapshots.save(messages=messages) if with_context else None,
    )
    return store


def local_graph(*, persistence, entry_node, observed):
    """使用真实图和包装器，只执行本地状态更新。"""
    def finish(state):
        observed["target"] = state["target"]
        return {
            "success": True,
            "messages": [AIMessage(content="done")],
            "findings": [{"summary": "done"}],
        }

    builder = StateGraph(State)
    builder.add_node(
        "recon",
        wrap_function_node(
            node_name="recon",
            node=finish,
            persistence=persistence,
            next_node_resolver=fixed_next_node(None),
        ),
    )
    builder.add_edge("recon", END)
    return compile_from_entry(builder, entry_node=entry_node)


@pytest.mark.parametrize(
    "failure, expected_code",
    [(RuntimeError, 1), (KeyboardInterrupt, 130), (EOFError, 1)],
)
def test_new_task_has_initial_checkpoint_before_graph_build(
    tmp_path, monkeypatch, capsys, failure, expected_code
):
    monkeypatch.setattr(cli, "uuid", SimpleNamespace(
        uuid4=lambda: SimpleNamespace(hex="task-new")
    ))

    def stop_after_checkpoint(*, persistence, entry_node):
        saved = persistence.checkpoint_store.load_latest(thread_id="task-new")
        assert saved is not None
        assert saved.next_node == entry_node == "recon"
        assert saved.state["target"] == "local-task"
        assert saved.context_ref is not None
        messages = persistence.context_snapshots.load(content_ref=saved.context_ref)
        assert [m.id for m in messages] == [
            "task-new:initial-system", "task-new:initial-user"
        ]
        raise failure("stopped before first node")

    monkeypatch.setattr(cli, "_build_graph", stop_after_checkpoint)

    assert cli.main(
        ["local-task", "--tip", "local-note"], runtime_directory=tmp_path
    ) == expected_code
    captured = capsys.readouterr()
    assert "任务 ID: task-new" in captured.out
    assert "python -m web_agent.main --resume task-new" in captured.out
    assert "运行结束" not in captured.out
    assert "输入已结束" not in captured.err
    events = list(open_store(tmp_path).iter_events("task-new"))
    assert [e.event_type for e in events] == [
        EventType.SYSTEM_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
        EventType.USER_MESSAGE,
        EventType.MESSAGE_SNAPSHOT,
        EventType.CHECKPOINT,
    ]


def test_new_task_can_use_interactive_input(tmp_path, monkeypatch, capsys):
    # Python 语法：iter() 与 next() 提供两次按顺序消费的输入。
    answers = iter(["  local-task  ", "  local-note  "])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    observed = {}
    monkeypatch.setattr(cli, "_build_graph", lambda **kwargs: local_graph(
        **kwargs, observed=observed
    ))

    assert cli.main([], runtime_directory=tmp_path) == 0
    output = capsys.readouterr()
    assert observed["target"] == "local-task"
    thread_id = re.search(r"任务 ID: ([0-9a-f]+)", output.out).group(1)
    store = open_store(tmp_path)
    checkpoint = CheckpointStore(store).load_latest(thread_id=thread_id)
    assert checkpoint is not None
    assert checkpoint.next_node is None
    messages = ContextSnapshotStore(store.blob_store).load(
        content_ref=checkpoint.context_ref
    )
    assert "local-note" in messages[1].content


def test_resume_preserves_identity_target_and_initial_messages(
    tmp_path, monkeypatch, capsys
):
    save_task(tmp_path)

    def forbidden_uuid():
        raise AssertionError("resume must not create a new identity")

    # 替换 cli 的模块引用，不影响框架内部使用的 uuid 模块。
    monkeypatch.setattr(cli, "uuid", SimpleNamespace(uuid4=forbidden_uuid))
    observed = {}
    monkeypatch.setattr(cli, "_build_graph", lambda **kwargs: local_graph(
        **kwargs, observed=observed
    ))

    assert cli.main(
        ["--resume", "task-existing"], runtime_directory=tmp_path
    ) == 0
    captured = capsys.readouterr()
    assert "任务 ID: task-existing" in captured.out
    assert observed["target"] == "saved-target"
    store = open_store(tmp_path)
    checkpoint = CheckpointStore(store).load_latest(thread_id="task-existing")
    assert checkpoint is not None
    assert checkpoint.next_node is None
    messages = ContextSnapshotStore(store.blob_store).load(
        content_ref=checkpoint.context_ref
    )
    assert [m.id for m in messages[:2]] == ["saved-system", "saved-user"]
    assert len(messages) == 3
    assert len([m for m in messages if isinstance(m, HumanMessage)]) == 1


def test_finished_task_does_not_build_graph_or_write_events(
    tmp_path, monkeypatch, capsys
):
    store = save_task(tmp_path, next_node=None)
    before = list(store.iter_events("task-existing"))

    def forbidden_graph(**kwargs):
        raise AssertionError("finished task must not initialize a graph")

    monkeypatch.setattr(cli, "_build_graph", forbidden_graph)
    assert cli.main(
        ["--resume", "task-existing"], runtime_directory=tmp_path
    ) == 0
    assert list(store.iter_events("task-existing")) == before
    assert "任务状态: 完成" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["local-task", "--resume", "task-existing"],
        ["--resume", "task-existing", "--tip", "new-note"],
        ["--resume", "   "],
        ["   ", "--tip", ""],
        ["--unknown-option"],
    ],
)
def test_invalid_arguments_exit_before_storage(tmp_path, arguments):
    directory = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit) as result:
        cli.main(arguments, runtime_directory=directory)
    assert result.value.code == 2
    assert not directory.exists()


def test_missing_task_does_not_initialize_graph(tmp_path, capsys):
    assert cli.main(["--resume", "missing"], runtime_directory=tmp_path) == 1
    captured = capsys.readouterr()
    assert "checkpoint not found" in captured.err
    assert list(open_store(tmp_path).iter_events("missing")) == []


def test_missing_context_does_not_initialize_graph(tmp_path, capsys):
    save_task(tmp_path, with_context=False)
    assert cli.main(
        ["--resume", "task-existing"], runtime_directory=tmp_path
    ) == 1
    assert "no context_ref" in capsys.readouterr().err


def test_broken_context_does_not_initialize_graph(tmp_path, capsys):
    store = open_store(tmp_path)
    store.append(
        thread_id="task-existing",
        event_type=EventType.CHECKPOINT,
        content={
            "schema_version": 2, "state": {}, "next_node": "recon",
            "context_ref": "sha256:" + "0" * 64,
        },
    )
    assert cli.main(
        ["--resume", "task-existing"], runtime_directory=tmp_path
    ) == 1
    assert "blob does not exist" in capsys.readouterr().err


def test_unknown_node_is_rejected_before_business_import(tmp_path, capsys):
    store = save_task(tmp_path, next_node="removed-node")
    before = list(store.iter_events("task-existing"))
    assert cli.main(
        ["--resume", "task-existing"], runtime_directory=tmp_path
    ) == 1
    assert "unknown entry node" in capsys.readouterr().err
    assert list(store.iter_events("task-existing")) == before


def test_entry_names_match_registered_workflow():
    # 解析声明而不导入业务图，检查启动前置校验不会遗漏实际节点。
    source = (Path(cli.__file__).parents[1] / "workflow" / "graph.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_graph"
    )
    names = {
        node.args[0].value
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_node"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    assert cli._ENTRY_NODES == names


@pytest.mark.parametrize("failure, expected_code", [(EOFError, 2), (KeyboardInterrupt, 130)])
def test_input_failure_does_not_create_storage(tmp_path, monkeypatch, failure, expected_code):
    def failed_input(prompt):
        raise failure()

    monkeypatch.setattr(builtins, "input", failed_input)
    directory = tmp_path / "not-created"
    assert cli.main([], runtime_directory=directory) == expected_code
    assert not directory.exists()


def test_storage_failure_does_not_initialize_graph(tmp_path, capsys):
    directory = tmp_path / "not-a-directory"
    directory.write_text("fixture", encoding="utf-8")
    assert cli.main(
        ["local-task", "--tip", ""], runtime_directory=directory
    ) == 1
    captured = capsys.readouterr()
    assert "启动或运行失败" in captured.err
    assert "任务 ID:" not in captured.out


_IMPORT_GUARD = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'web_agent.workflow.graph':
            raise AssertionError('unexpected business graph initialization')
sys.meta_path.insert(0, Guard())
"""


def run_python(source, *arguments):
    return subprocess.run(
        [sys.executable, "-c", _IMPORT_GUARD + source, *arguments],
        cwd=Path(__file__).resolve().parents[2],
        # Python 语法：字典解包复制环境，只覆盖子进程的文本编码设置。
        env={**os.environ, "PYTHONUTF8": "1"},
        input="", capture_output=True, text=True, encoding="utf-8", timeout=20,
    )


@pytest.mark.parametrize(
    "arguments, expected_code",
    [(["--help"], 0), (["--resume", ""], 2), (["task", "--resume", "id"], 2)],
)
def test_module_entry_parses_before_initialization(arguments, expected_code):
    result = run_python("""
import runpy
from web_agent.storage import events as event_store
class ForbiddenStore:
    def __init__(self, *args, **kwargs):
        raise AssertionError('argument handling must not create storage')
event_store.EventStore = ForbiddenStore
sys.argv = ['web_agent.main', *sys.argv[1:]]
runpy.run_module('web_agent.main', run_name='__main__')
""", *arguments)
    assert result.returncode == expected_code, result.stderr
    if expected_code == 0:
        assert "--resume" in result.stdout
    else:
        assert "usage:" in result.stderr


def test_new_resume_and_finished_paths_across_processes(tmp_path):
    first = run_python("""
from pathlib import Path
from web_agent.app import cli
cli.DEFAULT_RUNTIME_DIRECTORY = Path(sys.argv[1])
def stopped(**kwargs):
    raise RuntimeError('stop before first node')
cli._build_graph = stopped
raise SystemExit(cli.main(sys.argv[2:]))
""", str(tmp_path), "local-task", "--tip", "local-note")
    assert first.returncode == 1, first.stderr
    match = re.search(r"任务 ID: ([0-9a-f]+)", first.stdout)
    assert match is not None
    thread_id = match.group(1)

    second = run_python("""
from pathlib import Path
from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph
from web_agent.app import cli
from web_agent.runtime.execution import compile_from_entry
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.runtime.node_wrappers import wrap_function_node
from web_agent.domain.state import State
cli.DEFAULT_RUNTIME_DIRECTORY = Path(sys.argv[1])
def local_graph(*, persistence, entry_node):
    def finish(state):
        return {'success': True, 'messages': [AIMessage(content='done')]}
    builder = StateGraph(State)
    builder.add_node('recon', wrap_function_node(
        node_name='recon', node=finish, persistence=persistence,
        next_node_resolver=fixed_next_node(None),
    ))
    builder.add_edge('recon', END)
    return compile_from_entry(builder, entry_node=entry_node)
cli._build_graph = local_graph
raise SystemExit(cli.main(sys.argv[2:]))
""", str(tmp_path), "--resume", thread_id)
    assert second.returncode == 0, second.stderr
    assert f"任务 ID: {thread_id}" in second.stdout

    store = open_store(tmp_path)
    checkpoints = CheckpointStore(store)
    view = RecoveryLoader(
        checkpoint_store=checkpoints,
        message_rebuilder=MessageRebuilder(store),
        context_snapshots=ContextSnapshotStore(store.blob_store),
    ).load_latest(thread_id=thread_id)
    assert view is not None
    assert view.next_node is None
    restored = view.to_state()
    assert restored["target"] == "local-task"
    assert len(restored["messages"]) == 3
    before = list(store.iter_events(thread_id))

    third = run_python("""
from pathlib import Path
from web_agent.app import cli
cli.DEFAULT_RUNTIME_DIRECTORY = Path(sys.argv[1])
def forbidden(**kwargs):
    raise AssertionError('finished task must not build a graph')
cli._build_graph = forbidden
raise SystemExit(cli.main(sys.argv[2:]))
""", str(tmp_path), "--resume", thread_id)
    assert third.returncode == 0, third.stderr
    assert list(store.iter_events(thread_id)) == before
