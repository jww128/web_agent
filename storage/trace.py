"""Optional observation journal, independent of task commit/recovery storage."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


class TraceStore:
    def __init__(self, path):
        self.path = Path(path)

    def append(self, *, thread_id, run_id, node_execution_id, kind, data, call_id=None, tool_call_id=None):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(body.encode("utf-8")) > 2 * 1024 * 1024:
            raise ValueError("observation exceeds size limit")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path, timeout=0.05) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS observations (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT NOT NULL,
                run_id TEXT NOT NULL, node_execution_id TEXT, kind TEXT NOT NULL,
                call_id TEXT, tool_call_id TEXT, created_at TEXT NOT NULL, data_json TEXT NOT NULL)""")
            connection.execute("CREATE INDEX IF NOT EXISTS obs_thread ON observations(thread_id, sequence)")
            connection.execute("CREATE INDEX IF NOT EXISTS obs_call ON observations(thread_id, call_id)")
            connection.execute("INSERT INTO observations(thread_id,run_id,node_execution_id,kind,call_id,tool_call_id,created_at,data_json) VALUES(?,?,?,?,?,?,?,?)",
                               (thread_id, run_id, node_execution_id, kind, call_id, tool_call_id,
                                datetime.now(timezone.utc).isoformat(), body))
