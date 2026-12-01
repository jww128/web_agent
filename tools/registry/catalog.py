"""Explicit capability metadata and instance-local, on-demand tool assembly.

Factories are trusted application code, never discovered from arbitrary directories.
Listing metadata does not import a factory, load schemas or prepare an environment.
Each load creates tools for the supplied services; nothing is cached across runs.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool
    from web_agent.rag.runtime import RagRuntime
    from web_agent.storage.events import EventStore


class BrowserSession(Protocol):
    def invoke(self, action: str, args: dict) -> dict: ...
    def close(self) -> bool: ...


@dataclass(frozen=True)
class ToolServices:
    """Dependencies for one assembly. Injected browser sessions stay caller-owned."""

    events: EventStore | None = None
    rag: RagRuntime | None = None
    browser_session: BrowserSession | None = None


@dataclass(frozen=True)
class PackManifest:
    id: str
    version: str
    summary: str
    tools: tuple[str, ...]
    factory: str

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", self.id):
            raise ValueError("invalid pack id")
        if not isinstance(self.version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", self.version):
            raise ValueError("invalid pack version")
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("pack summary is required")
        if (not isinstance(self.tools, tuple) or not self.tools
                or any(not isinstance(name, str) or not name.isidentifier() for name in self.tools)
                or len(set(self.tools)) != len(self.tools)):
            raise ValueError("pack tools must be unique names")
        if not isinstance(self.factory, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", self.factory):
            raise ValueError("factory must be module:function")

    @classmethod
    def read(cls, path: Path) -> PackManifest:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {"id", "version", "summary", "tools", "factory"}:
            raise ValueError("invalid manifest fields")
        if not isinstance(data["tools"], list):
            raise ValueError("manifest tools must be a list")
        return cls(**{**data, "tools": tuple(data["tools"])})


_PACKS = Path(__file__).resolve().parents[1] / "packs"
BUILTIN_MANIFESTS = tuple(_PACKS / name / "manifest.json" for name in ("web", "browser", "code", "knowledge"))


def _resolve_factory(entrypoint: str) -> Callable[[ToolServices], Sequence[BaseTool]]:
    module, name = entrypoint.split(":")
    factory = getattr(import_module(module), name)
    if not callable(factory):
        raise TypeError("pack factory must be callable")
    return factory


class ToolRegistry:
    def __init__(self, manifests: Sequence[PackManifest] | None = None, *,
                 resolve_factory: Callable[[str], Callable[[ToolServices], Sequence[BaseTool]]] = _resolve_factory):
        entries = tuple(PackManifest.read(path) for path in BUILTIN_MANIFESTS) if manifests is None else tuple(manifests)
        self._packs: dict[str, PackManifest] = {}
        self._owners: dict[str, str] = {}
        for manifest in entries:
            if manifest.id in self._packs:
                raise ValueError(f"duplicate pack id: {manifest.id}")
            for name in manifest.tools:
                if name in self._owners:
                    raise ValueError(f"duplicate tool name: {name}")
                self._owners[name] = manifest.id
            self._packs[manifest.id] = manifest
        self._resolve_factory = resolve_factory

    def list_packs(self) -> tuple[PackManifest, ...]:
        return tuple(self._packs.values())

    def load_tools(self, pack_id: str, services: ToolServices) -> tuple[BaseTool, ...]:
        """Load a registered pack; reject incomplete or reordered factory output."""
        from langchain_core.tools import BaseTool

        manifest = self._packs[pack_id]
        result = tuple(self._resolve_factory(manifest.factory)(services))
        if (any(not isinstance(tool, BaseTool) for tool in result)
                or tuple(tool.name for tool in result) != manifest.tools):
            raise ValueError(f"factory output does not match manifest: {pack_id}")
        return result

    def select_profiles(self, profiles: Mapping[str, Sequence[str]], services: ToolServices) -> dict[str, list[BaseTool]]:
        """Validate the whole selection first, then load each needed pack once.

        Names and ordering come from the supplied static profile. Shared tools in
        this one assembly share a session; a later assembly gets fresh instances.
        """
        names = tuple(dict.fromkeys(name for profile in profiles.values() for name in profile))
        pack_ids = tuple(dict.fromkeys(self._owners[name] for name in names))
        loaded = {tool.name: tool for pack in pack_ids for tool in self.load_tools(pack, services)}
        return {profile: [loaded[name] for name in selected] for profile, selected in profiles.items()}
