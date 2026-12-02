"""Shared synthetic fixtures; no test collection or external initialization."""
import json
from web_agent.rag.client import LIBRARY, RagClient, RagHttpResponse, RagSettings


def card(**updates):
    result = {
        "score": 0.75, "id": "sample.record.count", "identity_hash": "a" * 64,
        "source_ref": "knowledge/example.md", "source_type": "file",
        "source_ranges": [[1, 3], [8, 9]], "line_basis": "markdown_1based",
        "category": "unknown", "topic_tags": [], "environment_tags": [], "inferred_fields": [],
        "situation_hash": "b" * 64, "record_hash": "c" * 64, "schema_version": "local-meta/v1",
        "Situation": "本地记录对象；已完成读取；计数字段存在且值为12；完整性尚未确认。",
        "Action": "核对本地记录数量。", "Expected": [{"when": "缺少计数字段", "handle": "保留未知状态"}],
        "Next_State": {"success": "记录数核对完成", "failure": "完整性仍未知"},
    }
    result.update(updates)
    return result


def response(hits=None, **updates):
    data = {"library": LIBRARY, "hits": [card()] if hits is None else hits}
    data.update(updates)
    return RagHttpResponse(200, json.dumps(data, ensure_ascii=False).encode("utf-8"))


class Transport:
    def __init__(self, result=None, error=None):
        self.result = response() if result is None else result
        self.error = error
        self.calls = []

    def post(self, url, body, *, timeout, max_bytes):
        self.calls.append((url, body, timeout, max_bytes))
        if self.error:
            raise self.error
        return self.result


def client(result=None, error=None, **settings):
    transport = Transport(result, error)
    return RagClient(RagSettings(enabled=True, **settings), transport), transport


def fact(text, *, kind="verified", created="2026-01-01T00:00:00Z", supersedes=None):
    return {"summary": text, "kind": kind, "created_at": created, "supersedes": supersedes or []}
