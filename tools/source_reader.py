"""source_reader 工具：源码审计辅助——拉取源码文件并分页返回给模型审阅。"""
import base64
import urllib3
import requests
from typing import Annotated
from langchain.tools import tool

from web_agent.tools.compress import _clean_source,FLAG_RE

urllib3.disable_warnings()

@tool
def source_reader(
    url: Annotated[str,"源码文件 URL，如 http://x/index.php.bak，或 php://filter 读取的 URL"],
    start_line: Annotated[int,"从第几行开始读取（1 起），默认 1"]=1,
    max_lines: Annotated[int,"本次最多读取多少行，默认 50"]=50,
    base64_decode: Annotated[bool,"响应体是否 base64 编码（php://filter 场景），True 则先解码再分行，默认 False"]=False,
    timeout: Annotated[float,"请求超时秒数，默认10"]=10.0,
)->dict:
    """
    获取源码文件内容并分页返回，用于源码审计。
    返回状态码、总行数、当前分页内容；未读完会提示用 start_line 继续翻页。
    """
    try:
        resp=requests.get(url,timeout=timeout,verify=False)
    except requests.exceptions.ConnectionError as e:
        return {
            "ok":False,
            "tool":"source_reader",
            "data":{
                "url":url,
            },
            "error":f"请求失败: {type(e).__name__}: {e}"
        }

    if resp.status_code != 200:
        return {
            "ok":False,
            "tool":"source_reader",
            "data":{
                "url":url,
                "status":resp.status_code,
            },
            "error":f"状态码 {resp.status_code}，无法获取源码"
        }

    content=resp.text
    if base64_decode:
        try:
            content=base64.b64decode(content).decode("utf-8",errors="replace")
        except Exception as e:
            return {
                "ok":False,
                "tool":"source_reader",
                "data":{
                    "url":url,
                },
                "error":f"[错误] base64 解码失败: {type(e).__name__}: {e}"
            }

    flag_hit=FLAG_RE.search(content)
    content=_clean_source(content)
    lines=content.splitlines()#拆行
    total=len(lines)#len为计算长度
    if start_line<1:
        start_line=1
    if start_line>total:
        return {
            "ok":False,
            "tool":"source_reader",
            "data":{
                "url":url,
                "total_lines":total,
            },
            "error":f"start_line={start_line} 超出总行数 {total}"
        }
    end=min(start_line+max_lines-1,total)

    body = "\n".join(lines[start_line - 1:end])
    return {
        "ok":True,
        "tool":"source_reader",
        "data":{
            "url":resp.url,
            "total_lines":total,
            "start_line":start_line,
            "end_line":end,
            "has_more":end<total,
            "next_start_line": end + 1 if end < total else None,
            "flag_found": flag_hit.group(0) if flag_hit else None,
            "lines": body,
        },
        "error":""
    }