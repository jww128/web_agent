import urllib3
import requests
from typing import Annotated, Optional
from langchain.tools import tool

from web_agent.tools.packs.web.response_projection import _parse_response, request_failure
from web_agent.domain.tool_results import tool_result

urllib3.disable_warnings()

@tool
def raw_http_request(
    url: Annotated[str, "完整 URL（含协议和你构造好的 payload）。特殊字符请自行 %xx 编码（空格用 %20），工具不会自动编码任何内容"],
    method: Annotated[str, "HTTP 方法：GET / POST / PUT / DELETE / HEAD 等，默认 GET"] = "GET",
    body: Annotated[Optional[str], "原始请求体（字符串），POST 时使用，不会做任何表单编码"] = None,
    headers: Annotated[Optional[dict], "自定义请求头，字典形式"] = None,
    timeout: Annotated[float, "请求超时秒数，默认 10"] = 10.0,
)->dict:
    """raw_http_request 工具：自由 payload 的 HTTP 请求，编码控制权完全交给调用者。"""
    try:
        resp = requests.request(
            method=method.upper(),
            url=url,
            data=body,
            headers=headers,
            timeout=timeout,
            verify=False,
        )
    except requests.exceptions.Timeout as exc:
        return request_failure("raw_http_request", url, exc, kind="timeout")
    except (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema, ValueError) as exc:
        return request_failure("raw_http_request", url, exc, kind="invalid_argument")
    except requests.exceptions.RequestException as exc:
        return request_failure("raw_http_request", url, exc, kind="request_failed")
    return tool_result("raw_http_request", _parse_response(resp))
