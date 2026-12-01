"""TCP discovery with distinct open, closed, and failed probes."""

import math
import socket
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated
from urllib.parse import urlsplit

from langchain.tools import tool

from web_agent.tools.packs.web.response_projection import flag_in
from web_agent.shared.json_bounds import clip_text
from web_agent.domain.tool_results import tool_result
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

_TOOL = "port_scan"


def _parse_ports(spec: str) -> list[int]:
    ports = set()
    for item in spec.split(","):
        if not item.strip():
            continue
        first, separator, last = item.strip().partition("-")
        low, high = int(first), int(last if separator else first)
        if not 1 <= low <= high <= 65535:
            raise ValueError("端口必须在 1 至 65535，范围起点不得大于终点")
        ports.update(range(low, high + 1))
    if not ports:
        raise ValueError("端口列表为空")
    return sorted(ports)


def _probe(host: str, port: int, timeout: float) -> tuple[str, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout) as connection:
            try:
                banner = connection.recv(256)
                if not banner and port in HTTP_PORTS:
                    connection.sendall(b"HEAD / HTTP/1.0\r\n\r\n")
                    banner = connection.recv(256)
            except OSError:
                banner = b""
            return "open", banner.decode("utf-8", errors="replace").strip()
    except ConnectionRefusedError:
        return "closed", ""
    except TimeoutError:
        return "timeout", ""
    except OSError:
        return "network_error", ""


@tool
def port_scan(
    target: Annotated[str, "授权目标主机名、IP 地址或 URL"],
    ports: Annotated[str, "端口列表或范围，默认常用端口"] = DEFAULT_PORTS,
    timeout: Annotated[float, "单个端口连接超时秒数，默认 2"] = 2.0,
    workers: Annotated[int, "并发线程数，默认 50"] = 50,
) -> dict:
    """返回开放端口和有界服务特征，并区分连接被拒与探测失败。"""
    try:
        parsed = urlsplit(target if "://" in target else "//" + target)
        host = parsed.hostname
        # Unbracketed bare IPv6 does not use URL host parsing.
        if "://" not in target and target.count(":") >= 2 and not target.startswith("["):
            host = target
        if not host or not math.isfinite(timeout) or timeout <= 0 or workers < 1:
            raise ValueError("目标主机、连接时限或并发数无效")
        port_list = _parse_ports(ports)
    except ValueError as exc:
        return tool_result(_TOOL, {}, kind="invalid_argument", error=str(exc))

    try:
        socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        return tool_result(_TOOL, {}, kind="dns_failed", error=str(exc))

    data = {"ports_scanned": len(port_list), "open_ports": []}
    counts = {"open": 0, "closed": 0, "timeout": 0, "network_error": 0}
    try:
        with ThreadPoolExecutor(max_workers=min(workers, 256, len(port_list))) as pool:
            outcomes = pool.map(lambda port: _probe(host, port, timeout), port_list)
            for port, (status, banner) in zip(port_list, outcomes):
                counts[status] += 1
                if status != "open":
                    continue
                if "flag_found" not in data and (candidate := flag_in(banner)):
                    data["flag_found"] = candidate
                if len(data["open_ports"]) < MAX_RESULTS:
                    row = {"port": port}
                    if port in KNOWN:
                        row["service"] = KNOWN[port]
                    if banner:
                        row["banner"] = clip_text(banner, 220)
                        if row["banner"] != banner:
                            data["truncated"] = True
                    data["open_ports"].append(row)
    except (OSError, RuntimeError) as exc:
        return tool_result(_TOOL, data, kind="scan_failed", error=str(exc))

    data["open_count"] = counts["open"]
    omitted = counts["open"] - len(data["open_ports"])
    if omitted:
        data.update(omitted=omitted, truncated=True)
    if counts["timeout"] or counts["network_error"]:
        data["probe_errors"] = {key: counts[key] for key in ("timeout", "network_error") if counts[key]}
        if not counts["open"] and not counts["closed"]:
            return tool_result(_TOOL, data, kind="probe_failed", error="没有收到可确认的端口状态")
        data["partial"] = True
    return tool_result(_TOOL, data)
