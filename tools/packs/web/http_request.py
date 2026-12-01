import requests
import urllib3
from typing import Annotated,Optional#Annotated为附带额外信息，Optional为选择，即或的含义
from langchain.tools import tool

from web_agent.tools.packs.web.response_projection import _parse_response, request_failure
from web_agent.domain.tool_results import tool_result

urllib3.disable_warnings()#屏蔽TLS告警

@tool
def http_request(
        method: Annotated[str,"HTTP 方法，如 GET / POST / DELETE / HEAD"],
        url: Annotated[str,"完整的目标URL(含协议，如 https://xxx.challenge.ctf.show/)"],
        params: Annotated[Optional[dict],"URL 查询参数，字典形式，如 {\"id\": \"1\"}"]=None,
        headers: Annotated[Optional[dict],"自定义请求头，字典形式"]=None,
        cookies: Annotated[Optional[dict],"Cookie,字典形式"]=None,
        data: Annotated[Optional[dict],"POST 请求体(表单)，字典形式"]=None,
        follow_redirects: Annotated[bool,"是否跟随重定向，默认 TRUE"]=True,
        timeout: Annotated[float,"请求超时秒数，默认为10"]=10.0
)->dict:#提示返回值类型
    """发送一个 HTTP 请求，返回状态码、关键响应头和响应体（截断），用于 Web 信息收集和漏洞探测。"""
    try:
        resp=requests.request(
            method=method.upper(),
            url=url,
            params=params,
            headers=headers,
            cookies=cookies,
            data=data,
            allow_redirects=follow_redirects,
            timeout=timeout,
            verify=False,#避免验证证书造成报错
        )
    except requests.exceptions.Timeout as exc:
        return request_failure("http_request", url, exc, kind="timeout")
    except (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema, ValueError) as exc:
        return request_failure("http_request", url, exc, kind="invalid_argument")
    except requests.exceptions.RequestException as exc:
        return request_failure("http_request", url, exc, kind="request_failed")
    return tool_result("http_request", _parse_response(resp))
