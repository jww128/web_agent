"""Deployment paths anchored to the package, without I/O during import.

This module is intentionally dependency-free except for the standard library;
the counter adapter can use it without importing CLI or production bootstrap.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ApplicationPaths:
    package_directory: Path

    @property
    def deployment_directory(self) -> Path:
        return self.package_directory.parent

    @property
    def runtime_directory(self) -> Path:
        return self.deployment_directory / ".runtime"

    @property
    def counter_assets(self) -> Path:
        return self.runtime_directory / "deepseek-v41"

    def find_environment_file(self) -> str:
        """Match the old module-entry search, starting at the package directory.

        Only production bootstrap calls this; an empty result tells dotenv not
        to restart discovery from the newly introduced app directory.
        """
        for directory in (self.package_directory, *self.package_directory.parents):
            candidate = directory / ".env"
            if candidate.is_file():
                return str(candidate)
        return ""


DEFAULT_PATHS = ApplicationPaths(Path(__file__).resolve().parents[1])
