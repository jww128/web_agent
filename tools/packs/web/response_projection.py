"""Field selection for HTTP responses and shared HTML extraction."""

import html
import re

from web_agent.shared.json_bounds import clip_text, json_bytes
from web_agent.domain.tool_results import tool_result

FLAG_RE = re.compile(r"(?<![\w.\-#])(?:flag|ctfshow)\{[^\s;:,}]{4,80}\}", re.I)
_KEEP_HEADERS = (
    "content-type", "location", "set-cookie", "www-authenticate", "refresh",
    "content-security-policy", "x-frame-options", "server", "x-powered-by",
    "content-length", "content-disposition", "content-range",
)


def flag_in(text: str) -> str | None:
    match = FLAG_RE.search(text)
    return match.group(0) if match else None


def _extract_zones(body: str) -> dict:
    text = re.sub(r"<style.*?</style>|<script\b[^>]*>.*?</script>", " ", body, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return {
        "comments": re.findall(r"<!--(.*?)-->", body, re.S),
        "scripts": re.findall(r"<script[^>]*>(.*?)</script>", body, re.I | re.S),
        "forms": re.findall(r"<form[^>]*>.*?</form>", body, re.I | re.S),
        "links": re.findall(r"""<a[^>]+href=["']([^"']+)["']""", body, re.I),
        "text": re.sub(r"\s+", " ", html.unescape(text)).strip(),
    }


def _parse_response(resp) -> dict:
    if getattr(resp, "encoding", "utf-8") in (None, "", "ISO-8859-1", "iso-8859-1", "ascii"):
        resp.encoding = resp.apparent_encoding or "utf-8"
    body = resp.text
    original_url = resp.url or ""
    url = clip_text(original_url, 768)
    headers = {key.lower(): value for key, value in resp.headers.items()}
    content_type = headers.get("content-type", "").lower()
    is_html = "html" in content_type or (
        not content_type and re.match(r"\s*<(?:!doctype|html|head|body|form)\b", body, re.I)
    )
    zones = _extract_zones(body) if is_html else {}
    text = zones.pop("text", body.strip())
    selected_text = clip_text(text, 1850)
    result = {"status": resp.status_code, "url": url}
    truncated = url != original_url or selected_text != text
    if selected_text:
        result["text"] = selected_text

    selected_headers = {}
    custom = sorted(key for key in headers if key.startswith("x-") and key not in _KEEP_HEADERS)
    for key in (*_KEEP_HEADERS, *custom):
        if key not in headers:
            continue
        safe_key = clip_text(key, 128)
        if safe_key != key:
            truncated = True
            continue
        value = clip_text(headers[key], 640 if key in {"set-cookie", "location"} else 320)
        if json_bytes({**selected_headers, key: value}) > 2200:
            truncated = True
            continue
        selected_headers[key] = value
        truncated |= value != headers[key]
    if selected_headers:
        result["headers"] = selected_headers

    selected_zones = {}
    for zone, values in zones.items():
        unique = list(dict.fromkeys(value.strip() for value in values if value.strip()))
        selected = [clip_text(value, 145) for value in unique[:4]]
        if selected:
            selected_zones[zone] = selected
        truncated |= selected != unique
    if selected_zones:
        result["zones"] = selected_zones
    candidate = flag_in(body) or next(
        (match for value in headers.values() if (match := flag_in(value))), None,
    )
    if candidate:
        result["flag_found"] = candidate
    if truncated:
        result["truncated"] = True
    return result


def request_failure(tool: str, url: str, exc: Exception, *, kind: str) -> dict:
    safe_url = clip_text(url, 768)
    data = {"url": safe_url}
    if safe_url != url:
        data["truncated"] = True
    return tool_result(tool, data, kind=kind, error=f"{type(exc).__name__}: {exc}")
