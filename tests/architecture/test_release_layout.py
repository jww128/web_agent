"""Final layout gates: reviewed collection, fixture ownership and preserved assertions."""
import ast
import hashlib
import importlib
import json

import pytest

from web_agent.tests.support.layout import ROOT
from web_agent.tests.support.suites import SUITES


def test_stage_catalog_resolves_only_reviewed_modules():
    for stage, paths in SUITES.items():
        assert paths and len(paths) == len(set(paths)), stage
        for relative in paths:
            assert relative.split("/")[0] not in {"manual", "题目实测"}
            path = (ROOT / "tests" / relative).resolve()
            assert path.is_relative_to(ROOT / "tests") and path.is_file()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith(("web_agent.tests.manual", "web_agent.tests.eval_")), path


def test_shared_fixtures_do_not_import_test_cases_or_register_tests():
    for path in (ROOT / "tests/support").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.FunctionDef) and node.name.startswith("test_") for node in tree.body), path
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("web_agent.tests."):
                assert node.module.startswith("web_agent.tests.support"), (path, node.module)


def test_all_pre_migration_cases_remain_with_their_assertions():
    fixture = json.loads((ROOT / "tests/fixtures/5b4_test_inventory.json").read_text(encoding="utf-8"))
    assert fixture["baseline_commit"] == "6ab2d51"

    class RemoveImports(ast.NodeTransformer):
        def visit_Import(self, node):
            return None
        def visit_ImportFrom(self, node):
            return None

    seen = set()
    for case in fixture["cases"]:
        key = (case["target"], case["name"])
        assert key not in seen
        seen.add(key)
        tree = ast.parse((ROOT / "tests" / case["target"]).read_text(encoding="utf-8"))
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == case["name"]]
        assert len(definitions) == 1, key
        if case["sha256"] is not None:
            normalized = RemoveImports().visit(definitions[0])
            assert hashlib.sha256(ast.dump(normalized).encode()).hexdigest() == case["sha256"], key


def test_offline_import_gate_rejects_manual_modules_before_initialization():
    with pytest.raises(AssertionError, match="forbids importing"):
        importlib.import_module("web_agent.tests.manual.test_entry_process")
