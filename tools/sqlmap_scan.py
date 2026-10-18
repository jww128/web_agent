import subprocess
import sys
import re
from collections import UserDict
from typing import Annotated,Optional

from langchain.tools import tool

KEY_MARKERS = [
    "is vulnerable", "injection point", "Parameter:", "Type:",
    "back-end DBMS", "sqlmap identified", "payload:",
    "not injectable", "all tested parameters",
]

def _extract_key_lines(output:str)->str:
    key_lines = [l.strip()[:200] for l in output.splitlines() if any(k in l for k in KEY_MARKERS)]
    return "\n".join(key_lines[:20]) or output[-500:]

def _parse_sqlmap(output:str)->dict:
    """解析 sqlmap 输出为结构化结论：是否注入、注入点列表、DBMS。"""
    result = {
        "vulnerable": False,
        "injectable_points": [],
        "dbms":"",
        "not_injectable": False,
        "raw_tail":output[-500:]
    }

    lines=output.splitlines()
    for i,line in enumerate(lines):
        m=re.search(r"Parameter:\s*([^\s(]+)\s*\(([^)]*)\)", line)
        if m:
            point={
                "param":m.group(1),
                "type":m.group(2).strip(),
                "title":line.strip()[:150]
            }
            for sub in lines[i+1:i+3]:
                tm=re.search(r"Type:\s*(.+)", sub)
                if tm:
                    point["type"]=tm.group(1).strip()
                    break
            result["injectable_points"].append(point)
            result["vulnerable"]=True

    for line in lines:
        m = re.search(r"back-end DBMS:\s*(.+)", line)
        if m:
            result["dbms"]=m.group(1).strip()
            break

    if not result["vulnerable"] and any(
        "not injectable" in l.lower() or "all tested parameters" in l.lower()
        for l in lines
    ):
        result["not_injectable"]=True

    if not result["injectable_points"]:
        result["raw_tail"]=_extract_key_lines(output)
    return result

@tool
def sqlmap_scan(
    url: Annotated[str, "目标 URL：GET 注入填含参数的 URL（如 http://x/index.php?id=1）；POST 注入填接口 URL（如 http://x/login.php）"],
    data: Annotated[Optional[str], "POST 请求体（原始表单字符串），如 username=admin&password=123；GET 场景留空"] = None,
    param: Annotated[Optional[str], "指定测试的参数名，如 id / username；留空则自动测所有参数"] = None,
    level: Annotated[int, "测试等级 1-5（越高越全越慢），默认 1"] = 1,
    timeout: Annotated[int, "扫描超时秒数，默认 90"] = 90,
)->dict:
    """
    用 sqlmap（venv 内的纯 Python 库）检测 SQL 注入，返回注入点/参数/注入类型/后端数据库结论。
    batch 自动应答，level 默认 1 控制速度。
    """
    cmd=[sys.executable,"-m","sqlmap.sqlmap",
         "-u",url,"--batch","--disable-coloring",
         "--level",str(level),"--risk","1","-v","0"]
    if data:
        cmd += ["--data",data]
    if param:
        cmd += ["-p",param]

    try:
        proc=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=timeout)
    except subprocess.TimeoutExpired:
        return {
            "ok":False,
            "tool":"sqlmap_scan",
            "data":{
                "url":url,
            },
            "error":f"sqlmap 运行超过 {timeout} 秒，已终止"
        }
    except FileNotFoundError:
        return {
            "ok":False,
            "tool":"sqlmap_scan",
            "data":{
                "url":url,
            },
            "error":"未找到 sqlmap，请先执行 uv add sqlmap"
        }

    parsed=_parse_sqlmap((proc.stdout or "") + (proc.stderr or ""))
    if proc.returncode != 0:
        return {
            "ok":False,
            "tool":"sqlmap_scan",
            "data":parsed,
            "error":f"sqlmap 退出码 {proc.returncode}",
        }
    return {
        "ok":True,
        "tool":"sqlmap_scan",
        "data":parsed,
        "error":""
    }
