"""Small session-bound current-task marker; never scans historical records."""
import json
import os
from pathlib import Path
import re
import tempfile


FILENAME = "active-agent.json"
SESSION_ENV = "WEB_AGENT_LAUNCH_SESSION"


def read_active(directory):
    try:
        with (Path(directory) / FILENAME).open("rb") as handle:
            raw = handle.read(8193)
        if len(raw) > 8192:
            return None
        value = json.loads(raw)
        if (not isinstance(value, dict) or value.get("version") != 1
                or value.get("status") not in {"running", "finished"}
                or type(value.get("pid")) is not int or value["pid"] <= 0
                or not isinstance(value.get("session_id"), str)
                or not re.fullmatch(r"[0-9a-f]{32}", value["session_id"])
                or any(not isinstance(value.get(key), str) or not 0 < len(value[key]) <= 2048
                       for key in ("thread_id", "run_id"))):
            return None
        return value
    except (OSError, ValueError, TypeError):
        return None


def _write(directory, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(raw) > 8192:
        raise ValueError("active task marker exceeds limit")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="active-agent-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
        os.replace(temporary, directory / FILENAME)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def publish_active(directory, session_id, thread_id, run_id, *, pid=None):
    if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-f]{32}", session_id):
        return False
    _write(directory, {"version": 1, "status": "running", "session_id": session_id,
                       "thread_id": thread_id, "run_id": run_id, "pid": os.getpid() if pid is None else pid})
    return True


def finish_active(directory, session_id, *, thread_id=None, run_id=None, pid=None):
    if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-f]{32}", session_id):
        return False
    marker = read_active(directory)
    pid = os.getpid() if pid is None else pid
    if (marker is None or marker["session_id"] != session_id or marker["pid"] != pid
            or (thread_id is not None and marker["thread_id"] != thread_id)
            or (run_id is not None and marker["run_id"] != run_id)):
        return False
    if marker["status"] != "finished":
        _write(directory, {**marker, "status": "finished"})
    return True
