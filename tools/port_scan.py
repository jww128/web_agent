import socket
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from langchain.tools import tool

DEFAULT_PORTS="21,22,23,25,53,80,110,135,139,143,443,445,993,995,1433,1521,3306,3389,5432,5900,6379,8080,8443,9000"
KNOWN = {
    21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "dns", 80: "http",
    110: "pop3", 135: "msrpc", 139: "netbios-ssn", 143: "imap", 443: "https",
    445: "microsoft-ds", 993: "imaps", 995: "pop3s", 1433: "mssql",
    1521: "oracle", 3306: "mysql", 3389: "rdp", 5432: "postgresql",
    5900: "vnc", 6379: "redis", 8080: "http-proxy", 8443: "https-alt",
    9000: "php-fpm",
}
#get指令为从字典里面查找键，若有对应值则返回，若无则返回""内容
HTTP_PORTS = {80, 443, 8000, 8080, 8443, 8888}
#{}为集合[]为列表list
MAX_RESULTS = 20

def _parse_ports(spec:str)->list[int]:
    ports = []#集合
    for part in spec.split(","):#将字符串按,划分为集合
        part = part.strip()#去除空格
        if not part:
            continue
        if "-" in part:
            a,b=part.split("-",1)#按-拆分的结果序列解包
            ports.extend(range(int(a),int(b)+1))
        else:
            ports.append(int(part))
    return sorted(set(ports))#set为去重，sorted为排序

def _probe(host:str,port:int,timeout:int)->tuple[int | None,str]:#tuple为二元组，即含两个元素的集合
    """TCP connect 探测：返回 (端口, banner)；未开放返回 (None, '')。"""
    try:
        #with为创建一个资源，使用完成后自动清理，as为将异常或对象命名
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            banner=""
            try:
                banner=s.recv(256).decode("utf-8",errors="replace").strip()
            except Exception:
                pass
            if not banner and port in HTTP_PORTS:
                try:
                    s.sendall(b"HEAD / HTTP/1.0\r\n\r\n")
                    banner=s.recv(256).decode("utf-8",errors="replace").strip()
                except Exception:
                    pass
            return port,banner
    except (socket.timeout,ConnectionRefusedError,OSError):
        return None,""

@tool
def port_scan(
        target:Annotated[str,"扫描目标：IP 或域名（可带协议头），如 10.10.10.1 或 http://xxx.challenge.ctf.show"],
        ports:Annotated[str,"端口列表，逗号分隔或范围（如 1-1000），默认 CTF 常用端口"]=DEFAULT_PORTS,
        timeout:Annotated[float,"单个端口连接超时秒数，默认 2"]=2.0,
        workers: Annotated[int, "并发线程数，默认 50"] = 50,
)->dict:
    """
    纯 Python 端口扫描（不依赖系统 nmap）：发现开放端口、已知服务名、服务 banner。
    用于侦察目标开放了哪些服务，辅助识别技术栈。
    """
    host=target
    if "://" in host:
        host=host.split("://")[1].split("/")[0]

    port_list=_parse_ports(ports)
    if not port_list:
        return {"ok": False, "tool": "port_scan", "data": {}, "error": "端口列表为空"}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results=list(ex.map(lambda p:_probe(host,p,timeout),port_list))
    open_ports=[{
        "port":p,"protocol":"tcp",
        "service":KNOWN.get(p,"unknown"),
        "banner":b[:120]
    } for p,b in results if p is not None]
    open_ports=open_ports[:MAX_RESULTS]

    if not open_ports:
        return {
            "ok": True,
            "tool": "port_scan",
            "data": {
                "target":target,
                "ports_scanned":len(port_list),
                "open_ports":[],
                "truncated":False
            },
            "error":""
        }
    return {
        "ok": True,
        "tool": "port_scan",
        "data": {
            "target":target,
            "ports_scanned":len(port_list),
            "open_ports":open_ports,
            "truncated": len([p for p, _ in results if p is not None]) > MAX_RESULTS
        },
        "error":""
    }