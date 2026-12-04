"""Bounded, read-only access to existing task storage. Constructors do no I/O."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from web_agent.storage.events import EventStore


def read_connection(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError("record database unavailable")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.2)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


class ReadOnlyBlobs:
    def __init__(self, root):
        self.root = Path(root)

    def get_text(self, reference):
        if not isinstance(reference, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", reference):
            raise ValueError("invalid content reference")
        digest = reference[7:]
        root = self.root.resolve()
        path = (root / digest[:2] / digest[2:]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("content path escapes storage")
        with path.open("rb") as handle:
            raw = handle.read(32 * 1024 * 1024 + 1)
        if len(raw) > 32 * 1024 * 1024:
            raise ValueError("content exceeds viewer read limit")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("content integrity mismatch")
        return raw.decode("utf-8")


class ReadOnlyEvents(EventStore):
    def __init__(self, database_path, blob_root=None):
        self.database_path = Path(database_path)
        self.blob_store = ReadOnlyBlobs(blob_root or self.database_path.parent / "blobs")

    def _connect(self):
        return read_connection(self.database_path)

    def initialize_database(self):
        raise PermissionError("viewer is read-only")

    def append(self, **kwargs):
        raise PermissionError("viewer is read-only")

    def iter_events(self, thread_id, *, start_sequence=1, end_sequence=None, limit=1000):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid event page size")
        query, arguments = "SELECT * FROM events WHERE thread_id=? AND sequence>=?", [thread_id, start_sequence]
        if end_sequence is not None:
            query += " AND sequence<=?"
            arguments.append(end_sequence)
        query += " ORDER BY sequence LIMIT ?"
        arguments.append(limit)
        with closing(self._connect()) as connection:
            rows = connection.execute(query, arguments).fetchall()
        yield from (self._row_to_event(row) for row in rows)

    def rows(self, query, parameters=()):
        with closing(self._connect()) as connection:
            return [dict(row) for row in connection.execute(query, parameters).fetchall()]


class ReadOnlyTrace:
    def __init__(self, path):
        self.path = Path(path)
        self.error_type = None

    def rows(self, query, parameters=()):
        if not self.path.is_file():
            return []
        try:
            with closing(read_connection(self.path)) as connection:
                result = [dict(row) for row in connection.execute(query, parameters).fetchall()]
            self.error_type = None
            return result
        except (OSError, sqlite3.Error) as exc:
            self.error_type = type(exc).__name__
            return []

    def page(self, thread_id, after=0, limit=100):
        rows = self.rows("SELECT * FROM observations WHERE thread_id=? AND sequence>? ORDER BY sequence LIMIT ?",
                         (thread_id, after, limit))
        for row in rows:
            try:
                row["data"] = json.loads(row.pop("data_json"))
            except ValueError:
                row["data"] = {"unavailable": True, "error_type": "invalid_observation"}
        return rows


def task_summaries(database_path, trace_path, offset):
    sources = [(Path(database_path), "events")]
    if trace_path is not None:
        sources.append((Path(trace_path), "observations"))
    sources = [(path, table) for path, table in sources if path.is_file()]
    if not sources:
        return []
    with closing(read_connection(sources[0][0])) as connection:
        parts = [f"SELECT thread_id,MAX(created_at) AS updated_at,COUNT(*) AS count FROM {sources[0][1]} GROUP BY thread_id"]
        if len(sources) == 2:
            connection.execute("ATTACH DATABASE ? AS trace_source", (sources[1][0].resolve().as_uri() + "?mode=ro",))
            parts.append("SELECT thread_id,MAX(created_at) AS updated_at,COUNT(*) AS count FROM trace_source.observations GROUP BY thread_id")
        query = "SELECT thread_id,MAX(updated_at) AS updated_at,SUM(count) AS count FROM (" + " UNION ALL ".join(parts)
        query += ") GROUP BY thread_id ORDER BY updated_at DESC,thread_id DESC LIMIT 51 OFFSET ?"
        return [dict(row) for row in connection.execute(query, (offset,)).fetchall()]
