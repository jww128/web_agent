"""Capability assembly and dispatch using neutral tools and isolated stores only."""
import ast
from dataclasses import FrozenInstanceError, replace
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langgraph.graph import END, StateGraph

from web_agent.domain.state import State
from web_agent.observability.events import EventRecorder
from web_agent.runtime.execution import compile_from_entry
from web_agent.runtime.tool_execution import make_tool_node
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.tools.registry import catalog
from web_agent.tools.registry.catalog import PackManifest, ToolRegistry, ToolServices
from web_agent.tools.registry.profiles import STATIC_PROFILES, load_static_profiles
from web_agent.tests.support.dependency_graph import import_targets, production_sources


from web_agent.tests.support.layout import ROOT, source_paths


def neutral_tool(name="fixture_count"):
    def count(value: int = 1) -> dict:
        """Return a synthetic count without external operations."""
        return {"count": value}
    return StructuredTool.from_function(count, name=name)


def manifest(**updates):
    return replace(PackManifest("fixture", "1.0.0", "Synthetic records", ("fixture_count",),
                                "fixture.pack:create_tools"), **updates)


def store(path):
    return EventStore(path / "events.sqlite3", BlobStore(path / "blobs"))


def test_metadata_listing_never_resolves_factories_or_creates_tools(monkeypatch):
    monkeypatch.setattr(catalog, "import_module", lambda *_: pytest.fail("metadata imported implementation"))
    before = set(sys.modules)
    registry = ToolRegistry()
    entries = registry.list_packs()
    assert [entry.id for entry in entries] == ["web", "browser", "code", "knowledge"]
    assert set(sys.modules) == before
    assert all(entry.summary and entry.factory and entry.tools for entry in entries)
    with pytest.raises(FrozenInstanceError):
        entries[0].summary = "changed"
    assert registry.list_packs() == entries


@pytest.mark.parametrize("updates", [
    {"id": "../invalid"}, {"version": "next"}, {"summary": ""}, {"factory": "no_separator"},
    {"tools": ()}, {"tools": ("duplicate", "duplicate")}, {"tools": (1,)},
])
def test_invalid_manifest_contract_is_rejected(updates):
    with pytest.raises(ValueError):
        manifest(**updates)


@pytest.mark.parametrize("change", ["extra", "missing", "wrong_tools", "not_object"])
def test_manifest_file_validation(tmp_path, change):
    data = json.loads(catalog.BUILTIN_MANIFESTS[0].read_text(encoding="utf-8"))
    if change == "extra":
        data["unrecognized"] = True
    elif change == "missing":
        del data["version"]
    elif change == "wrong_tools":
        data["tools"] = "fixture_count"
    else:
        data = []
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        PackManifest.read(path)


def test_duplicate_identity_or_tool_owner_and_unknown_selection_fail_before_loading():
    with pytest.raises(ValueError, match="duplicate pack"):
        ToolRegistry([manifest(), manifest(tools=("another",))])
    with pytest.raises(ValueError, match="duplicate tool"):
        ToolRegistry([manifest(), manifest(id="second")])
    registry = ToolRegistry([manifest()], resolve_factory=lambda _: pytest.fail("invalid selection loaded a pack"))
    with pytest.raises(KeyError):
        registry.load_tools("missing", ToolServices())
    with pytest.raises(KeyError):
        registry.select_profiles({"fixture": ["fixture_count", "missing"]}, ToolServices())


@pytest.mark.parametrize("output", [[], ["not a tool"], [neutral_tool("other")],
                                   [neutral_tool(), neutral_tool()]])
def test_factory_output_must_match_manifest(output):
    registry = ToolRegistry([manifest()], resolve_factory=lambda _: lambda services: output)
    with pytest.raises(ValueError, match="factory output"):
        registry.load_tools("fixture", ToolServices())


def test_factory_failure_propagates_without_caching_partial_result():
    attempts = []
    def factory(services):
        attempts.append(services)
        if len(attempts) == 1:
            raise RuntimeError("synthetic factory failure")
        return [neutral_tool()]
    registry = ToolRegistry([manifest()], resolve_factory=lambda _: factory)
    with pytest.raises(RuntimeError, match="synthetic"):
        registry.load_tools("fixture", ToolServices())
    assert registry.load_tools("fixture", ToolServices())[0].name == "fixture_count"
    assert len(attempts) == 2


def test_static_profiles_preserve_names_order_and_share_only_within_one_assembly():
    calls = []
    entries = ToolRegistry().list_packs()
    def resolve(entry):
        metadata = next(pack for pack in entries if pack.factory == entry)
        def factory(services):
            calls.append((metadata.id, services))
            return tuple(neutral_tool(name) for name in metadata.tools)
        return factory
    registry = ToolRegistry(entries, resolve_factory=resolve)
    first_services, second_services = ToolServices(), ToolServices()
    first = load_static_profiles(registry=registry, services=first_services)
    second = load_static_profiles(registry=registry, services=second_services)
    assert {key: tuple(t.name for t in value) for key, value in first.items()} == dict(STATIC_PROFILES)
    assert tuple(t.name for t in first["recon"]) == ("http_request", "dirsearch_scan", "browser", "port_scan")
    assert tuple(t.name for t in first["exploit"]) == ("raw_http_request", "http_request", "source_reader", "run_python_in_docker", "browser", "sqlmap_scan")
    assert first["recon"][0] is first["exploit"][1]
    assert first["recon"][2] is first["exploit"][4]
    assert first["recon"][0] is not second["recon"][0]
    assert [pack for pack, _ in calls] == ["web", "browser", "code"] * 2
    assert all(services is first_services for _, services in calls[:3])
    assert all(services is second_services for _, services in calls[3:])


@pytest.mark.parametrize("pack", ["web", "code"])
def test_builtin_factories_copy_only_explicit_module_exports(monkeypatch, pack):
    registry = ToolRegistry()
    metadata = next(entry for entry in registry.list_packs() if entry.id == pack)
    original = []
    for name in metadata.tools:
        path = "web_agent.tools.packs." + pack + (".tools" if pack == "code" else "." + name)
        module = ModuleType(path)
        item = neutral_tool(name)
        item.metadata = {"fixture": ["original"]}
        setattr(module, name, item)
        monkeypatch.setitem(sys.modules, path, module)
        original.append(item)
    first = registry.load_tools(pack, ToolServices())
    second = registry.load_tools(pack, ToolServices())
    assert tuple(item.name for item in first) == metadata.tools
    assert all(a is not b and a is not c for a, b, c in zip(first, second, original))
    first[0].metadata["fixture"].append("changed")
    assert second[0].metadata == original[0].metadata == {"fixture": ["original"]}


def compile_tools(events, tools, **options):
    builder = StateGraph(State)
    builder.add_node("fixture_tools", make_tool_node(tools, events=events, recorder=EventRecorder(events), **options))
    builder.add_edge("fixture_tools", END)
    return compile_from_entry(builder, entry_node="fixture_tools")


def invoke(graph, name="fixture_count", args=None, *, thread="fixture", call_id="fixture-call"):
    message = AIMessage(id="fixture-request", content="", tool_calls=[{
        "name": name, "args": args if args is not None else {"value": 4}, "id": call_id,
    }])
    return graph.invoke({"messages": [message]}, {"configurable": {"thread_id": thread}})["messages"][-1]


def test_new_registered_capability_dispatches_and_reuses_saved_result_without_graph_changes(tmp_path, monkeypatch):
    module = ModuleType("fixture.pack")
    calls = []
    def factory(services):
        @tool
        def fixture_count(value: int) -> dict:
            """Return a neutral count from supplied services."""
            calls.append(services.events)
            return {"count": value}
        return [fixture_count]
    module.create_tools = factory
    monkeypatch.setitem(sys.modules, "fixture.pack", module)
    events = store(tmp_path)
    registry = ToolRegistry([manifest()])
    loaded = registry.load_tools("fixture", ToolServices(events=events))
    graph = compile_tools(events, loaded)
    first = invoke(graph)
    first.id = "fixture-result"
    EventRecorder(events).record_message(thread_id="fixture", message=first)
    again = invoke(compile_tools(events, loaded))
    assert (again.id, again.tool_call_id, again.content, again.status) == (first.id, first.tool_call_id, first.content, first.status)
    assert calls == [events]
    assert json.loads(invoke(graph, thread="other").content) == {"count": 4}
    assert calls == [events, events]


def test_tool_validation_hides_raw_values_and_quota_gate_precedes_dispatch(tmp_path):
    events = store(tmp_path)
    invalid = invoke(compile_tools(events, [neutral_tool()]), args={"value": "SYNTHETIC_PRIVATE_ARGUMENT"})
    assert json.loads(invalid.content)["error_kind"] == "invalid_argument"
    assert "SYNTHETIC_PRIVATE_ARGUMENT" not in invalid.content
    assert invalid.tool_call_id == "fixture-call" and invalid.status == "error"
    denied = invoke(compile_tools(events, [neutral_tool()], allowed_calls=lambda state: []))
    assert denied.status == "error" and denied.tool_call_id == "fixture-call"


def test_tool_exception_propagates_without_fabricating_a_result(tmp_path):
    @tool
    def fixture_count(value: int) -> dict:
        """Report a synthetic unavailable dependency."""
        raise TimeoutError("synthetic timeout")
    events = store(tmp_path)
    with pytest.raises(TimeoutError, match="synthetic"):
        invoke(compile_tools(events, [fixture_count]))
    assert list(events.iter_events("fixture")) == []


@pytest.mark.parametrize("rag_enabled", [False, True])
def test_knowledge_pack_binds_services_and_retains_public_schema(tmp_path, rag_enabled):
    calls = []
    def retrieve(thread, call_id, query, top_k):
        calls.append((thread, call_id, query, top_k))
        return {"status": "empty", "hits": [], "batch_event_id": "fixture-batch"}
    rag = SimpleNamespace(retrieve=retrieve) if rag_enabled else None
    history, knowledge = ToolRegistry().load_tools("knowledge", ToolServices(events=store(tmp_path), rag=rag))
    assert set(history.tool_call_schema.model_json_schema()["properties"]) == {"archive_event_id", "message_id", "cursor"}
    assert set(knowledge.tool_call_schema.model_json_schema()["properties"]) == {"query", "top_k"}
    message = knowledge.invoke({"type": "tool_call", "name": "knowledge_retrieve", "id": "fixture-call",
                                "args": {"query": "synthetic records", "top_k": 2}},
                               {"configurable": {"thread_id": "fixture"}})
    assert message.tool_call_id == "fixture-call" and json.loads(message.content)["data"]["hits"] == []
    assert calls == ([("fixture", "fixture-call", "synthetic records", 2)] if rag_enabled else [])


def test_tools_migrated_without_changing_operational_functions_or_parameter_schemas():
    baseline = json.loads((ROOT / "tests/fixtures/5b2_tool_contracts.json").read_text(encoding="utf-8"))
    for module, hashes in baseline.items():
        if module == "contracts/errors":
            # Framework error propagation was deliberately repaired in 5B-3;
            # the execution/validation tests cover its changed contract.
            continue
        tree = ast.parse((ROOT / "tools" / (module + ".py")).read_text(encoding="utf-8"))
        definitions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        if module == "packs/browser/tools":
            browser = next(node for node in ast.walk(definitions["make_browser_tool"])
                           if isinstance(node, ast.FunctionDef) and node.name == "browser")
            for node in ast.walk(browser):
                if isinstance(node, ast.Name) and node.id == "session":
                    node.id = "_session"
            definitions["browser"] = browser
        for name, expected in hashes.items():
            assert hashlib.sha256(ast.dump(definitions[name]).encode()).hexdigest() == expected, (module, name)


def test_internal_imports_use_new_locations_and_package_initializers_are_inert():
    moves = json.loads((ROOT / "tests/support/migration_5b3.json").read_text(encoding="utf-8"))
    retired = {"web_agent.tools." + name for name in moves}
    for old, new in moves.items():
        assert (ROOT / "tools" / (new + ".py")).is_file()
        assert (ROOT / "tools" / (old + ".py")).exists() == (old in {"http_request", "raw_http_request"})
    for path in [*production_sources(ROOT), *source_paths(ROOT)]:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        assert not (set(import_targets(ROOT, path, tree)) & retired), path
    for path in (ROOT / "tools").rglob("__init__.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert all(isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                   and isinstance(node.value.value, str) for node in tree.body), path


@pytest.mark.parametrize("name", ["http_request", "raw_http_request"])
def test_known_external_imports_forward_lazily(monkeypatch, name):
    path = ROOT / "tools" / (name + ".py")
    scope = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    with pytest.raises(AttributeError):
        scope["__getattr__"]("unrecognized")
    fake = ModuleType("fixture")
    expected = object()
    setattr(fake, name, expected)
    monkeypatch.setitem(sys.modules, "web_agent.tools.packs.web." + name, fake)
    assert scope["__getattr__"](name) is expected
