"""Non-secret startup configuration and expected process commands."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
import os
from pathlib import Path
import sys
import tomllib

from web_agent.app.paths import DEFAULT_PATHS


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    created: str
    executable: str

    def as_dict(self):
        return {"pid": self.pid, "created": self.created, "executable": self.executable}


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    command: tuple[str, ...]
    directory: Path
    port: int

    def matches(self, executable, argv):
        if os.path.normcase(os.path.abspath(executable)) != os.path.normcase(os.path.abspath(self.command[0])):
            return False
        # Flag ordering may differ; duplicate options or extra arguments are rejected.
        def options(args):
            prefix, values = [], {}
            index = 0
            while index < len(args):
                token = args[index]
                if token.startswith("--") or token in {"-m", "-ngl", "-c"}:
                    if token in values:
                        return None
                    if token == "--embedding":
                        values[token] = True
                    elif index + 1 < len(args):
                        index += 1
                        values[token] = args[index]
                    else:
                        return None
                else:
                    prefix.append(token)
                index += 1
            return prefix, values
        expected, actual = options(self.command[1:]), options(tuple(argv)[1:])
        return actual is not None and actual == expected


@dataclass(frozen=True)
class LaunchConfig:
    embedding_executable: str = r"F:\llama.cpp\llama-b11401-bin-win-cuda-13.4-x64\llama-server.exe"
    embedding_model: str = r"F:\llama.cpp\models\embedding\Qwen3-Embedding-0.6B-Q8_0.gguf"
    embedding_port: int = 8081
    embedding_dimensions: int = 1024
    embedding_context: int = 4096
    embedding_gpu_layers: int = 0
    rag_python: str = str(DEFAULT_PATHS.deployment_directory.parent / "RAG/.venv/Scripts/python.exe")
    rag_directory: str = str(DEFAULT_PATHS.deployment_directory.parent / "RAG")
    rag_port: int = 8091
    startup_timeout: float = 120.0
    probe_timeout: float = 65.0
    poll_interval: float = 0.5
    agent_stop_timeout: float = 15.0
    service_stop_timeout: float = 5.0

    def __post_init__(self):
        for name in ("embedding_port", "rag_port"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 65535:
                raise ValueError(f"invalid {name}")
        if self.embedding_port == self.rag_port:
            raise ValueError("service ports must differ")
        for name in ("embedding_dimensions", "embedding_context"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"invalid {name}")
        if type(self.embedding_gpu_layers) is not int or self.embedding_gpu_layers < 0:
            raise ValueError("invalid embedding_gpu_layers")
        for name in ("startup_timeout", "probe_timeout", "poll_interval", "agent_stop_timeout", "service_stop_timeout"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")
        for name in ("embedding_executable", "embedding_model", "rag_python", "rag_directory"):
            value = getattr(self, name)
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError(f"{name} must be an absolute path")

    @classmethod
    def read(cls, path=None):
        if path is None:
            return cls()
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        if set(data) - {field.name for field in fields(cls)}:
            raise ValueError("unknown launch configuration field")
        return replace(cls(), **data)

    @property
    def embedding_url(self):
        return f"http://127.0.0.1:{self.embedding_port}"

    @property
    def rag_url(self):
        return f"http://127.0.0.1:{self.rag_port}/query"

    def specs(self):
        return (
            ServiceSpec("embedding", (self.embedding_executable, "-m", self.embedding_model,
                        "--embedding", "-ngl", str(self.embedding_gpu_layers), "-c", str(self.embedding_context),
                        "--host", "127.0.0.1", "--port", str(self.embedding_port)),
                        Path(self.embedding_executable).parent, self.embedding_port),
            ServiceSpec("rag", (self.rag_python, "-B", "-m", "ctf_rag.local_low_precision", "serve",
                        "--endpoint", self.embedding_url, "--host", "127.0.0.1", "--port", str(self.rag_port)),
                        Path(self.rag_directory), self.rag_port),
        )

    def agent_command(self, arguments):
        return (sys.executable, "-B", "-m", "web_agent.app.launcher.agent_worker", *arguments)
