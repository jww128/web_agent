"""Entry, composition and model compatibility; all services and content are synthetic."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import dotenv
import pytest
from langchain_core.messages import HumanMessage

from web_agent.app import bootstrap, cli
from web_agent.app.paths import ApplicationPaths, DEFAULT_PATHS
from web_agent.context.settings import ContextSettings
from web_agent.models.budget import ApiBudget, ApiBudgetExceeded
from web_agent.models.gateway import ModelGateway
from web_agent.models.input_count import ASSET_DIRECTORY
from web_agent.observability.model_calls import call_records
from web_agent.rag.client import RagSettings
from web_agent.storage.events import EventType
from web_agent.tests.support.dependency_graph import dependency_graph, import_targets, production_sources
from web_agent.tests.support.model_call_fixture import recorded_fixture
from web_agent.tests.support.model_gateway import store
from web_agent.workflow import graph as workflow


from web_agent.tests.support.layout import ROOT, source_paths


@pytest.mark.parametrize("code", [0, 130])
def test_thin_module_entry_dispatches_to_injected_cli_without_initialization(monkeypatch, code):
    calls = []
    monkeypatch.setattr(cli, "main", lambda: calls.append("cli") or code)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    assert stopped.value.code == code and calls == ["cli"]


def test_default_resource_roots_match_pre_migration_locations(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert DEFAULT_PATHS.package_directory == ROOT
    assert cli.DEFAULT_RUNTIME_DIRECTORY == ROOT.parent / ".runtime"
    assert ASSET_DIRECTORY == ROOT.parent / ".runtime" / "deepseek-v41"


@pytest.mark.parametrize("location", ["package", "deployment", "absent"])
def test_environment_discovery_starts_at_old_package_root_without_reading_files(monkeypatch, tmp_path, location):
    package = tmp_path / "fixture-package"
    expected = {"package": package / ".env", "deployment": tmp_path / ".env", "absent": None}[location]
    examined = []
    def is_file(path):
        examined.append(path)
        # No real credential file is created, probed or opened.
        return path == expected or path == package / "app" / ".env"
    monkeypatch.setattr(Path, "is_file", is_file)
    assert ApplicationPaths(package).find_environment_file() == (str(expected) if expected else "")
    assert examined[0] == package / ".env"
    assert package / "app" / ".env" not in examined


def valid_environment(monkeypatch):
    monkeypatch.setenv("CONTEXT_WINDOW", "1000000")
    monkeypatch.setenv("CONTEXT_OUTPUT_RESERVE", "1000")
    monkeypatch.setenv("WEB_AGENT_RAG_ENABLED", "false")
    monkeypatch.delenv("WEB_AGENT_FACT_FIELDS", raising=False)


@pytest.mark.parametrize("name,value", [
    ("CONTEXT_WINDOW", "invalid"), ("WEB_AGENT_RAG_ENABLED", "invalid"),
    ("WEB_AGENT_RAG_QUERY_LIMIT", "invalid"), ("WEB_AGENT_FACT_FIELDS", "invalid"),
])
def test_all_configuration_is_rejected_before_production_dependencies(monkeypatch, name, value):
    valid_environment(monkeypatch)
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda **kwargs: False)
    monkeypatch.setattr(bootstrap, "DEFAULT_PATHS", SimpleNamespace(find_environment_file=lambda: ""))
    monkeypatch.setattr(bootstrap, "load_services", lambda *_: pytest.fail("invalid configuration initialized models"))
    monkeypatch.setattr(bootstrap, "RagClient", lambda *_: pytest.fail("invalid configuration initialized RAG"))
    with pytest.raises(ValueError):
        bootstrap.build_runtime_graph(persistence=object(), entry_node="recon")


def test_unknown_checkpoint_entry_is_rejected_before_environment_lookup(monkeypatch):
    monkeypatch.setattr(bootstrap, "DEFAULT_PATHS", SimpleNamespace(
        find_environment_file=lambda: pytest.fail("invalid entry read configuration")))
    with pytest.raises(ValueError, match="unknown entry"):
        bootstrap.build_runtime_graph(persistence=object(), entry_node="fixture-missing")


@pytest.mark.parametrize("enabled", [False, True])
def test_bootstrap_supplies_all_dependencies_to_workflow(monkeypatch, enabled):
    valid_environment(monkeypatch)
    monkeypatch.setenv("WEB_AGENT_RAG_ENABLED", str(enabled).lower())
    order, received = [], {}
    services, persistence, result = object(), object(), object()
    monkeypatch.setattr(bootstrap, "DEFAULT_PATHS", SimpleNamespace(find_environment_file=lambda: ""))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda **kwargs: order.append(("environment", kwargs)))
    monkeypatch.setattr(bootstrap, "load_services", lambda settings: order.append(("services", settings)) or services)
    def client(settings):
        order.append(("rag", settings))
        return SimpleNamespace(settings=settings)
    def graph(**kwargs):
        order.append(("graph", None))
        received.update(kwargs)
        return result
    monkeypatch.setattr(bootstrap, "RagClient", client)
    monkeypatch.setattr(workflow, "build_graph", graph)
    assert bootstrap.build_runtime_graph(persistence=persistence, entry_node="recon") is result
    assert [item[0] for item in order] == ["environment", "services", *(["rag"] if enabled else []), "graph"]
    assert order[0][1] == {"dotenv_path": ""}
    assert received["services"] is services and received["persistence"] is persistence
    assert received["settings"].window == 1000000
    assert received["rag_settings"].enabled is enabled
    assert (received["rag_client"] is not None) is enabled


def test_workflow_never_falls_back_to_production_initialization():
    with pytest.raises(ValueError, match="services must be supplied"):
        workflow.build_graph(persistence=object(), settings=ContextSettings(100000, 1000), rag_settings=RagSettings())
    with pytest.raises(ValueError, match="injected client"):
        workflow.build_graph(persistence=object(), settings=ContextSettings(100000, 1000),
                             services=object(), rag_settings=RagSettings(enabled=True))


def test_pre_migration_model_record_fields_hashes_and_filtered_blobs_match(tmp_path):
    fixture = json.loads((ROOT / "tests/fixtures/5b3_model_calls.json").read_text(encoding="utf-8"))
    assert fixture["baseline_commit"] == "1ea06dc" and fixture["synthetic"] is True
    assert recorded_fixture(ModelGateway, tmp_path) == fixture["expected"]


def test_non_message_result_retains_unknown_reservation_without_replay(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "fixture", max_calls=1)
    def invoke(call):
        return ModelGateway(events).invoke(call=call, messages=[HumanMessage(content="SYNTHETIC_INPUT")],
            thread_id="fixture", role="primary", stage="fixture", epoch=0, budget=budget,
            model_name="deepseek-flash", max_output=100)
    with pytest.raises(TypeError, match="BaseMessage"):
        invoke(lambda: {"unsupported": "synthetic"})
    assert call_records(events, "fixture")[0]["result"] is None
    with pytest.raises(ApiBudgetExceeded):
        invoke(lambda: pytest.fail("unknown result was replayed"))


def test_start_record_failure_prevents_dispatch(tmp_path, monkeypatch):
    events = store(tmp_path)
    append = events.append
    def fail(**kwargs):
        if kwargs["event_type"] == EventType.MODEL_CALL_STARTED:
            raise OSError("synthetic start publication failure")
        return append(**kwargs)
    monkeypatch.setattr(events, "append", fail)
    with pytest.raises(OSError, match="synthetic"):
        ModelGateway(events).invoke(call=lambda: pytest.fail("dispatch preceded started publication"),
            messages=[HumanMessage(content="SYNTHETIC_INPUT")], thread_id="fixture",
            role="primary", stage="fixture", epoch=0)
    assert list(events.iter_events("fixture")) == []


def test_moved_policy_cli_provider_and_budget_definitions_are_unchanged():
    fixture = json.loads((ROOT / "tests/fixtures/5b3_structure.json").read_text(encoding="utf-8"))
    assert fixture["baseline_commit"] == "1ea06dc"
    for item in [*fixture["functions"], *fixture["constants"]]:
        tree = ast.parse((ROOT / item["target"]).read_text(encoding="utf-8"))
        candidates = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == item["name"]]
        candidates += [n for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == item["name"] for t in n.targets)]
        assert len(candidates) == 1, item["name"]
        assert hashlib.sha256(ast.dump(candidates[0]).encode()).hexdigest() == item["sha256"], item["name"]


def test_entry_modules_are_retired_and_dependency_direction_is_explicit():
    retired = {"web_agent." + name for name in ("graph", "input_count", "deepseek_chat", "model_calls", "debug_utils")}
    for name in retired:
        assert not (ROOT / (name.split(".")[-1] + ".py")).exists()
    for path in [*production_sources(ROOT), *source_paths(ROOT)]:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        assert not set(import_targets(ROOT, path, tree)) & retired, path
    for module, targets in dependency_graph(ROOT).items():
        if module.startswith("web_agent.workflow"):
            assert not any(t.startswith("web_agent.app") for t in targets), module
        if module.startswith("web_agent.models"):
            assert not any(t.startswith(("web_agent.workflow", "web_agent.context")) for t in targets), module
    for directory in ("app", "workflow", "models", "models/providers"):
        tree = ast.parse((ROOT / directory / "__init__.py").read_text(encoding="utf-8"))
        assert all(isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
                   for n in tree.body), directory
