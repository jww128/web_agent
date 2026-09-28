import requests
import urllib3
from typing import Annotated,Optional#Annotated为附带额外信息，Optional为选择，即或的含义
from langchain.tools import tool

from web_agent.tools.compress import _parse_response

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
    except requests.exceptions.Timeout:
        return {
            "ok":False,
            "tool":"http_request",
            "data":{
                "url":url,
            },
            "error":f"请求超时({timeout})秒"
        }
    except requests.exceptions.RequestException as e:
        return {
            "ok":False,
            "tool":"http_request",
            "data":{
                "url":url,
            },
            "error":f"{type(e).__name__}: {e}"
        }

    data_out=_parse_response(resp)
    return {
        "ok":True,
        "tool":"http_request",
        "data":data_out,
        "error":""
    }
