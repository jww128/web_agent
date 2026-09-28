import requests
import docker
from typing import Annotated
from langchain.tools import tool

docker_client = docker.from_env()

@tool
def run_python_in_docker(
    code: Annotated[str,"需要执行的完整 Python 代码"],
    network: Annotated[str,"容器网络模式：'none' 断网（默认，安全）/ 'bridge' 可访问外网（需要联网打靶时用）"]="none",
    timeout: Annotated[int,"执行超过秒数，超时强制终止容器，默认30"]=30,
)->dict:
    """
    在隔离的 python:3.10-slim 容器中运行 Python 代码，返回 stdout/stderr。
    用于执行模型编写的 exploit / 解码 / 解压 / 分析脚本。
    """
    try:
        container=docker_client.containers.run(
            image="python:3.10-slim",
            command=["python","-c",code],
            detach=True,
            network_mode=network,
            mem_limit="512m",
            remove=False,
            stdout=True,
            stderr=True,
        )
    except docker.errors.ImageNotFound:
        return {
            "ok":False,
            "tool":"run_python_in_docker",
            "data":{},
            "error":"镜像 python:3.10-slim 不存在，请先执行 docker pull python:3.10-slim"
        }
    except docker.errors.DockerException as e:
        return {
            "ok":False,
            "tool":"run_python_in_docker",
            "data":{},
            "error":f"Docker 不可用: {type(e).__name__}: {e}"
        }

    try:
        result=container.wait(timeout=timeout)
    except requests.exceptions.ReadTimeout:
        try:
            container.kill()
        except Exception:
            pass
        container.remove()
        return {
            "ok":False,
            "tool":"run_python_in_docker",
            "data":{
                "timed_out":True,
            },
            "error":f"代码运行超过 {timeout} 秒，已强制终止并清理容器"
        }

    stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
    stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
    container.remove()

    exit_code=result.get("StatusCode")
    return {
        "ok":exit_code == 0,
        "tool":"run_python_in_docker",
        "data":{
            "exit_code":exit_code,
            "stdout":stdout.strip(),
            "stderr":stderr.strip(),
        },
        "error": "" if exit_code == 0 else f"退出码 {exit_code}",
    }
