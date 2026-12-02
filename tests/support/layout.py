"""Explicit test source inventory; never traverse runtime or task material."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIRECTORIES = (
    "app", "architecture", "context", "domain", "models", "observability",
    "rag", "runtime", "runtime/rollback", "runtime/snapshots", "storage", "tools",
    "support", "manual",
)


def source_paths(root: Path = ROOT):
    tests = root / "tests"
    return sorted({*tests.glob("*.py"), *(path for directory in DIRECTORIES
                                        for path in (tests / directory).glob("*.py"))})
