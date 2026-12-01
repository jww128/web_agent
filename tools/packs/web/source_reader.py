"""Fetch source text with byte-bounded, lossless line/offset pagination."""

import base64
import binascii
import hashlib
from typing import Annotated

import requests
import urllib3
from langchain.tools import tool

from web_agent.tools.packs.web.response_projection import flag_in, request_failure
from web_agent.shared.json_bounds import clip_text
from web_agent.domain.tool_results import tool_result

urllib3.disable_warnings()

_TOOL = "source_reader"


@tool
def source_reader(
    url: Annotated[str, "源码文件 URL"],
    start_line: Annotated[int, "从第几行开始读取（1 起），默认 1"] = 1,
    max_lines: Annotated[int, "本次最多读取多少行，默认 50"] = 50,
    base64_decode: Annotated[bool, "先将响应体作为 Base64 解码，默认 False"] = False,
    timeout: Annotated[float, "请求超时秒数，默认 10"] = 10.0,
    start_offset: Annotated[int, "长行内字符偏移，翻页时使用 next_start_offset"] = 0,
    source_version: Annotated[str | None, "翻页时原样传入上次返回的 source_version"] = None,
) -> dict:
    """返回有界源码页。has_more 为真时传入 next_start_line、next_start_offset 和 source_version。"""
    if start_line < 1 or max_lines < 1 or start_offset < 0:
        return tool_result(_TOOL, {}, kind="invalid_argument", error="行号、行数或字符偏移无效")
    try:
        response = requests.get(url, timeout=timeout, verify=False)
    except requests.exceptions.Timeout as exc:
        return request_failure(_TOOL, url, exc, kind="timeout")
    except (requests.exceptions.RequestException, ValueError) as exc:
        return request_failure(_TOOL, url, exc, kind="request_failed")

    original_url = response.url or url
    safe_url = clip_text(original_url, 768)
    data = {"url": safe_url, "status": response.status_code}
    if safe_url != original_url:
        data["truncated"] = True
    if response.status_code != 200:
        return tool_result(_TOOL, data, kind="http_status", error=f"状态码 {response.status_code}")
    text = response.text
    if base64_decode:
        try:
            text = base64.b64decode("".join(text.split()), validate=True).decode("utf-8", errors="replace")
        except (binascii.Error, ValueError) as exc:
            return tool_result(_TOOL, data, kind="decode_failed", error=f"Base64 解码失败：{exc}")

    text = text.encode("utf-8", errors="replace").decode("utf-8")
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if source_version is not None and source_version != version:
        return tool_result(_TOOL, data, kind="source_changed", error="源码已经变化，请从第一页重读")

    lines = text.splitlines(keepends=True)
    line = start_line - 1
    data.update(total_lines=len(lines), source_version=version)
    if (line >= len(lines) and (lines or line or start_offset)) or (
        line < len(lines) and start_offset >= len(lines[line])
    ):
        return tool_result(_TOOL, data, kind="invalid_range", error="起始位置超出源码范围")

    remaining = "".join(lines[line:line + max_lines])[start_offset:]
    body = clip_text(remaining, 5600)
    cursor_line, cursor_offset = line, start_offset
    remaining_chars = len(body)
    while cursor_line < len(lines) and remaining_chars >= len(lines[cursor_line]) - cursor_offset:
        remaining_chars -= len(lines[cursor_line]) - cursor_offset
        cursor_line += 1
        cursor_offset = 0
    cursor_offset += remaining_chars
    has_more = cursor_line < len(lines)
    data.update(start_line=start_line, start_offset=start_offset,
                end_line=cursor_line + bool(cursor_offset), lines=body, has_more=has_more)
    if has_more:
        data.update(next_start_line=cursor_line + 1, next_start_offset=cursor_offset)
    if (candidate := flag_in(text)):
        data["flag_found"] = candidate
    return tool_result(_TOOL, data)
