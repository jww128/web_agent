"""Read-only low-precision RAG contract; importing it performs no I/O."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


LIBRARY = "local_low_precision_v1"
METADATA_SCHEMA = "local-meta/v1"
_HASH = re.compile(r"[0-9a-f]{64}")
_PARTS = ("Situation", "Action", "Expected", "Next_State")
_METADATA = (
    "id", "identity_hash", "source_ref", "source_type", "source_ranges", "line_basis",
    "category", "topic_tags", "environment_tags", "inferred_fields", "situation_hash",
    "record_hash", "schema_version",
)


@dataclass(frozen=True, slots=True)
class RagSettings:
    enabled: bool = False
    endpoint: str = "http://127.0.0.1:8091/query"
    timeout_seconds: float = 65
    response_max_bytes: int = 2 * 1024 * 1024
    query_max_chars: int = 1000
    category: str | None = None

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("RAG enabled must be a boolean")
        if not isinstance(self.endpoint, str):
            raise ValueError("RAG endpoint must be a string")
        try:
            parsed = urlsplit(self.endpoint)
        except ValueError:
            raise ValueError("RAG endpoint URL is invalid") from None
        if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
                or parsed.path != "/query" or parsed.query or parsed.fragment
                or parsed.username is not None or parsed.password is not None):
            raise ValueError("RAG endpoint must be a loopback HTTP /query URL")
        try:
            port = parsed.port
        except ValueError:
            raise ValueError("RAG endpoint port is invalid") from None
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("RAG endpoint port is invalid")
        if (type(self.timeout_seconds) not in (int, float)
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError("RAG timeout must be finite and positive")
        if type(self.response_max_bytes) is not int or self.response_max_bytes <= 0:
            raise ValueError("RAG response byte limit must be a positive integer")
        if type(self.query_max_chars) is not int or not 100 <= self.query_max_chars <= 4000:
            raise ValueError("RAG query character limit must be between 100 and 4000")
        if self.category is not None and (not isinstance(self.category, str) or not self.category.strip()):
            raise ValueError("RAG category must be a nonempty string or None")

    @classmethod
    def from_environment(cls, values: Mapping[str, str] | None = None) -> RagSettings:
        values = os.environ if values is None else values
        enabled = values.get("WEB_AGENT_RAG_ENABLED", "false").strip().lower()
        if enabled not in ("true", "false", "1", "0"):
            raise ValueError("WEB_AGENT_RAG_ENABLED must be true, false, 1 or 0")
        try:
            timeout = float(values.get("WEB_AGENT_RAG_TIMEOUT_SECONDS", "65"))
            response_limit = int(values.get("WEB_AGENT_RAG_RESPONSE_MAX_BYTES", str(2 * 1024 * 1024)))
            query_limit = int(values.get("WEB_AGENT_RAG_QUERY_MAX_CHARS", "1000"))
        except (ValueError, TypeError):
            raise ValueError("RAG numeric configuration is invalid") from None
        category = values.get("WEB_AGENT_RAG_CATEGORY", "").strip() or None
        return cls(enabled=enabled in ("true", "1"),
                   endpoint=values.get("WEB_AGENT_RAG_ENDPOINT", "http://127.0.0.1:8091/query"),
                   timeout_seconds=timeout, response_max_bytes=response_limit,
                   query_max_chars=query_limit, category=category)


@dataclass(frozen=True, slots=True)
class RagHttpResponse:
    status_code: int
    body: bytes


class RagTransport(Protocol):
    def post(self, url: str, body: bytes, *, timeout: float, max_bytes: int) -> RagHttpResponse: ...


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UrllibRagTransport:
    """One bounded request; no redirects, environment proxies or retries."""

    def post(self, url: str, body: bytes, *, timeout: float, max_bytes: int) -> RagHttpResponse:
        request = Request(url, data=body, method="POST", headers={
            "Content-Type": "application/json; charset=utf-8", "Accept": "application/json",
        })
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        try:
            response = opener.open(request, timeout=timeout)
        except HTTPError as error:
            response = error
        with response:
            return RagHttpResponse(response.code, response.read(max_bytes + 1))


@dataclass(frozen=True, slots=True)
class RagQueryResult:
    status: str
    hits: tuple[dict, ...] = ()
    error_kind: str | None = None
    rejected_hits: int = 0
    http_status: int | None = None


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError("nonfinite JSON value")


def _valid_hit(hit):
    if not isinstance(hit, dict) or not all(key in hit for key in (*_METADATA, *_PARTS, "score")):
        return False
    if type(hit["score"]) not in (int, float):
        return False
    try:
        if not math.isfinite(hit["score"]):
            return False
    except OverflowError:
        return False
    if any(not isinstance(hit[key], str) or not hit[key].strip()
           for key in ("id", "source_ref", "category", "Situation")):
        return False
    if any(not isinstance(hit[key], str) or not _HASH.fullmatch(hit[key])
           for key in ("identity_hash", "record_hash", "situation_hash")):
        return False
    if hit["schema_version"] != METADATA_SCHEMA or hit["source_type"] not in ("file", "web"):
        return False
    if hit["line_basis"] not in ("markdown_1based", "web_text_0based"):
        return False
    start = 1 if hit["line_basis"] == "markdown_1based" else 0
    ranges = hit["source_ranges"]
    if (not isinstance(ranges, list) or not ranges
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) is not int for value in pair)
                   or pair[0] < start or pair[1] < pair[0] for pair in ranges)):
        return False
    for key in ("topic_tags", "environment_tags", "inferred_fields"):
        if (not isinstance(hit[key], list)
                or any(not isinstance(value, str) or not value.strip() for value in hit[key])):
            return False
    if any(field not in _PARTS for field in hit["inferred_fields"]):
        return False
    if not isinstance(hit["Action"], str) or not isinstance(hit["Expected"], list):
        return False
    if any(not isinstance(item, dict) or set(item) != {"when", "handle"}
           or any(not isinstance(value, str) for value in item.values()) for item in hit["Expected"]):
        return False
    next_state = hit["Next_State"]
    return (isinstance(next_state, dict) and set(next_state) == {"success", "failure"}
            and all(isinstance(value, str) for value in next_state.values()))


class RagClient:
    def __init__(self, settings: RagSettings, transport: RagTransport | None = None):
        self.settings = settings
        self.transport = transport if transport is not None else UrllibRagTransport()

    def query(self, query: str, limit: int = 3, category: str | None = None) -> RagQueryResult:
        if not self.settings.enabled:
            return RagQueryResult("disabled")
        category = self.settings.category if category is None else category
        if (not isinstance(query, str) or not query.strip() or len(query) > self.settings.query_max_chars
                or type(limit) is not int or not 1 <= limit <= 5
                or category is not None and (not isinstance(category, str) or not category.strip())):
            return RagQueryResult("error", error_kind="invalid_argument")
        payload = {"query": query, "limit": limit}
        if category is not None:
            payload["category"] = category
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (ValueError, UnicodeError):
            return RagQueryResult("error", error_kind="invalid_argument")
        if not 0 < len(body) <= 16000:
            return RagQueryResult("error", error_kind="invalid_argument")
        try:
            response = self.transport.post(self.settings.endpoint, body, timeout=self.settings.timeout_seconds,
                                           max_bytes=self.settings.response_max_bytes)
        except TimeoutError:
            return RagQueryResult("error", error_kind="timeout")
        except URLError as error:
            return RagQueryResult("error", error_kind="timeout" if isinstance(error.reason, TimeoutError)
                                  else "service_unavailable")
        except OSError:
            return RagQueryResult("error", error_kind="service_unavailable")
        if len(response.body) > self.settings.response_max_bytes:
            return RagQueryResult("error", error_kind="response_too_large", http_status=response.status_code)
        if response.status_code != 200:
            kind = {400: "invalid_argument", 404: "endpoint_not_found", 502: "service_unavailable"}
            return RagQueryResult("error", error_kind=kind.get(response.status_code, "http_error"),
                                  http_status=response.status_code)
        try:
            data = json.loads(response.body.decode("utf-8"), object_pairs_hook=_strict_object,
                              parse_constant=_nonfinite)
        except (ValueError, UnicodeError, RecursionError):
            return RagQueryResult("error", error_kind="invalid_response", http_status=200)
        if (not isinstance(data, dict) or data.get("library") != LIBRARY
                or not isinstance(data.get("hits"), list) or len(data["hits"]) > limit):
            return RagQueryResult("error", error_kind="invalid_response", http_status=200)
        hits = tuple({key: hit[key] for key in (*_METADATA, *_PARTS, "score")}
                     for hit in data["hits"] if _valid_hit(hit))
        rejected = len(data["hits"]) - len(hits)
        if data["hits"] and not hits:
            return RagQueryResult("error", error_kind="invalid_response", rejected_hits=rejected, http_status=200)
        return RagQueryResult("ready" if hits else "empty", hits=hits, rejected_hits=rejected, http_status=200)
