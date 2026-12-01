"""Execute Python in Docker and report bounded, structured diagnostics."""

from typing import Annotated

import docker
import requests
from langchain.tools import tool
from urllib3.exceptions import ReadTimeoutError

from web_agent.tools.packs.web.response_projection import flag_in
from web_agent.shared.json_bounds import clip_text
from web_agent.domain.tool_results import tool_result

_TOOL = "run_python_in_docker"
_DOCKER_ERRORS = (docker.errors.DockerException, requests.exceptions.RequestException)


def _excerpt(text: str, limit: int) -> str:
    head = clip_text(text, limit)
    if head == text:
        return text
    half = (limit - 24) // 2
    return clip_text(text, half) + "\n[…省略…]\n" + clip_text(text[::-1], half)[::-1]


@tool
def run_python_in_docker(
    code: Annotated[str, "需要执行的完整 Python 代码"],
    network: Annotated[str, "容器网络模式，默认 none，可按需用 bridge"] = "none",
    timeout: Annotated[int, "执行超时秒数，默认 30"] = 30,
) -> dict:
    """在隔离的 Python 容器中执行脚本，返回退出状态和关键日志。"""
    if timeout < 1 or not network:
        return tool_result(_TOOL, {}, kind="invalid_argument", error="执行时限或容器网络参数无效")

    try:
        client = docker.from_env(timeout=10)
    except _DOCKER_ERRORS as exc:
        return tool_result(_TOOL, {}, kind="docker_unavailable", error=str(exc))

    container = None
    data = {}
    kind, error = None, ""
    try:
        container = client.containers.create(
            image="python:3.10-slim", command=["python", "-c", code],
            network_mode=network, mem_limit="512m",
        )
        container.start()
        try:
            status = container.wait(timeout=timeout)
            exit_code = status.get("StatusCode")
            data["exit_code"] = exit_code
            if exit_code != 0:
                kind, error = "execution_failed", f"退出码 {exit_code}"
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if not isinstance(exc, requests.exceptions.Timeout) and not any(
                isinstance(value, ReadTimeoutError) for value in (*exc.args, exc.__cause__, exc.__context__)
            ):
                raise
            kind, error = "timeout", f"代码运行超过 {timeout} 秒"

        try:
            for stream in ("stdout", "stderr"):
                raw = container.logs(stdout=stream == "stdout", stderr=stream == "stderr")
                content = raw.decode("utf-8", errors="replace").strip()
                if content:
                    shown = _excerpt(content, 3000 if stream == "stdout" else 2200)
                    data[stream] = shown
                    if shown != content:
                        data["truncated"] = True
                    if "flag_found" not in data and (candidate := flag_in(content)):
                        data["flag_found"] = candidate
        except _DOCKER_ERRORS as exc:
            if kind is None:
                kind, error = "logs_failed", str(exc)
            else:
                data["logs_unavailable"] = True
    except docker.errors.ImageNotFound:
        kind, error = "image_missing", "镜像 python:3.10-slim 不存在"
    except _DOCKER_ERRORS as exc:
        kind, error = ("execution_failed" if container is not None else "start_failed"), str(exc)
    finally:
        try:
            if container is not None:
                container.remove(force=True)
        except _DOCKER_ERRORS as exc:
            if kind is None:
                kind, error = "cleanup_failed", str(exc)
            else:
                detail = clip_text(str(exc), 384)
                data["cleanup_error"] = detail
                if detail != str(exc):
                    data["truncated"] = True
        finally:
            try:
                client.close()
            except _DOCKER_ERRORS as exc:
                if kind is None:
                    kind, error = "cleanup_failed", str(exc)
    return tool_result(_TOOL, data, kind=kind, error=error)
