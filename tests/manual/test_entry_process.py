"""Owner-run subprocess acceptance; excluded from the offline suite."""
import os
import re
import subprocess
import sys
import pytest
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.runtime.message_rebuilder import MessageRebuilder


from web_agent.tests.support.layout import ROOT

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
        cwd=ROOT.parent,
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
