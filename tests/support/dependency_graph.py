"""Inspect Python import edges without importing any inspected module."""
from __future__ import annotations

import ast
from pathlib import Path


PRODUCTION_DIRECTORIES = (
    "app", "domain", "shared", "storage", "models", "context", "rag",
    "runtime", "workflow", "observability", "tools",
)


def production_sources(root: Path):
    paths = list(root.glob("*.py"))
    for directory in PRODUCTION_DIRECTORIES:
        base = root / directory
        if base.is_dir():
            paths.extend(base.rglob("*.py"))
    return sorted(paths)


def module_name(root: Path, path: Path):
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(["web_agent", *parts])


def import_targets(root: Path, path: Path, tree):
    module = module_name(root, path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                prefix = package.split(".")[:len(package.split(".")) - node.level + 1]
                base = ".".join([*prefix, *([base] if base else [])])
            yield base
            yield from (base + "." + alias.name for alias in node.names)


def dependency_graph(root: Path):
    trees = {path: ast.parse(path.read_text(encoding="utf-8-sig")) for path in production_sources(root)}
    modules = {module_name(root, path) for path in trees}
    return {
        module_name(root, path): set(import_targets(root, path, tree)) & modules
        for path, tree in trees.items()
    }


def cycles(graph):
    def reachable(start):
        seen, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph[node] - seen)
        return seen

    reach = {node: reachable(node) for node in graph}
    remaining, result = set(graph), []
    for node in sorted(graph):
        if node not in remaining:
            continue
        component = {other for other in reach[node] if node in reach[other]}
        remaining -= component
        if len(component) > 1 or node in graph[node]:
            result.append(sorted(component))
    return result
