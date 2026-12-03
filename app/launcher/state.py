"""Small atomic registry, separate from task events, snapshots and credentials."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time


class StateStore:
    def __init__(self, directory):
        self.directory = Path(directory)

    @contextmanager
    def locked(self):
        import msvcrt
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "control.lock").open("a+b") as handle:
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            deadline = time.monotonic() + 5
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("another launch command is updating service state; retry shortly") from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

    def load(self):
        path = self.directory / "state.json"
        if not path.exists():
            return {"version": 1, "run": None, "stopping": None, "services": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("version") != 1
                or set(data) != {"version", "run", "stopping", "services"}
                or not isinstance(data["services"], dict)
                or set(data["services"]) - {"agent", "rag", "embedding"}):
            raise ValueError("invalid service registry; refusing process control")
        for record in [*data["services"].values(), *([data["run"]] if data["run"] else []),
                       *([data["stopping"]] if data["stopping"] else [])]:
            identity = record.get("identity") if isinstance(record, dict) else None
            if (not isinstance(identity, dict) or set(identity) != {"pid", "created", "executable"}
                    or type(identity["pid"]) is not int or identity["pid"] <= 0
                    or any(not isinstance(identity[key], str) or not identity[key] for key in ("created", "executable"))):
                raise ValueError("invalid process identity; refusing process control")
        for key in ("run", "stopping"):
            if data[key] is not None and (not isinstance(data[key], dict)
                    or not isinstance(data[key].get("token"), str) or not data[key]["token"]):
                raise ValueError("invalid lifecycle token; refusing process control")
        return data

    def save(self, data):
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix="state-", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(data, handle, ensure_ascii=False, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.directory / "state.json")
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
