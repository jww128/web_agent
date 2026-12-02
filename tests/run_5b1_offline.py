"""Run only the reviewed 5B-1 cases, with isolation installed before collection.

Use the existing agent interpreter; this worktree supplies the web_agent package.
No plugin discovery, live evaluation modules, credentials or runtime assets are used.
"""
from __future__ import annotations

import argparse
import importlib.abc
import multiprocessing.process
import os
from pathlib import Path
import socket
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
BASELINE_FILES = (
    "test_context_plan.py", "test_history_archive.py", "test_history_codec.py",
    "test_context_snapshot.py", "test_checkpoint_context.py",
    "test_context_compression.py", "test_context_runtime.py",
)
REGRESSION_FILES = (
    "test_rag_store.py", "test_rag_recovery.py", "test_rag_graph.py",
    "test_branch_summary_batches.py", "test_structured_facts.py", "test_fact_collection.py",
)


def forbidden(*args, **kwargs):
    raise AssertionError("5B-1 offline check attempted external I/O")


class OfflineImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.startswith("web_agent.tests.eval_")
                or fullname.split(".")[0] in {"playwright", "docker", "dirsearch", "sqlmap"}):
            raise AssertionError(f"5B-1 offline check forbids importing {fullname}")
        return None


def protect_files(event, args):
    if event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn", "os.startfile"}:
        forbidden()
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0]))
    if any(part.lower() in {".runtime", ".runtime_eval", "题目实测"} for part in path.parts):
        raise AssertionError("5B-1 offline check forbids runtime data and assets")
    if path.name == ".env" or (path.name.startswith(".env.") and not path.name.endswith(".example")):
        raise AssertionError("5B-1 offline check forbids credential files")


def main(*, stage="5B-1", additional_files=(), contract_files=("test_foundation_contracts.py",), deselect=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Run only existing cases")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT.parent))
    import web_agent
    web_agent.__path__ = [str(ROOT)]
    os.chdir(ROOT.parent)
    for key in list(os.environ):
        if (key.endswith(("_API_KEY", "_API_TOKEN"))
                or key.startswith(("WEB_AGENT_", "CONTEXT_", "SUMMARY_MAX_", "COMPRESSION_"))):
            os.environ.pop(key)
    os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", LANGCHAIN_TRACING_V2="false",
                      LANGSMITH_TRACING="false", WEB_AGENT_RAG_ENABLED="false")
    os.environ.pop("PYTEST_ADDOPTS", None)
    os.environ.pop("PYTEST_PLUGINS", None)
    sys.meta_path.insert(0, OfflineImports())
    sys.addaudithook(protect_files)
    for name in ("connect", "connect_ex"):
        setattr(socket.socket, name, forbidden)
    socket.create_connection = socket.getaddrinfo = forbidden
    multiprocessing.process.BaseProcess.start = forbidden
    os.system = forbidden
    if hasattr(os, "startfile"):
        os.startfile = forbidden

    import dotenv
    dotenv.load_dotenv = forbidden
    from web_agent.models import input_count as input_count
    input_count.load_deepseek_counter = forbidden
    from web_agent.app import bootstrap
    from web_agent.workflow import graph as graph
    bootstrap.load_services = forbidden
    # Production bootstrap must not discover credential files during these tests.
    from types import SimpleNamespace
    bootstrap.DEFAULT_PATHS = SimpleNamespace(find_environment_file=lambda: "")
    assert Path(graph.__file__).resolve().parent == ROOT / "workflow", "wrong worktree imported"

    import pytest
    files = list(BASELINE_FILES)
    if not args.baseline:
        files.extend((*REGRESSION_FILES, *additional_files, *contract_files))
    assert len(files) == len(set(files)), "duplicate offline test selection"
    temp = ROOT / (".pytest-" + stage.lower().replace("-", "") + "-" + uuid.uuid4().hex[:12])
    print(f"{stage} package: {ROOT}\n{stage} temporary storage: {temp}", flush=True)
    options = ["-p", "no:cacheprovider", "-q", "--tb=short", "--show-capture=no",
               "--basetemp", str(temp), "--confcutdir", str(ROOT / "tests")]
    if args.collect_only:
        options.append("--collect-only")
    options.extend("--deselect=web_agent/tests/" + name for name in deselect)
    return pytest.main([*options, *(str(ROOT / "tests" / name) for name in files)])


if __name__ == "__main__":
    raise SystemExit(main())
