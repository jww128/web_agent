# Web Agent 单机启动手册

v1.2 的本地知识库配置、RAG 服务启动顺序、分页恢复及验收说明见 [RAG 接入与验收手册](./v1.2_RAG接入与验收手册.md)。

适用于当前 Windows 终端版本。首次验收选择一道有已知答案的授权 Web 题目，准备目标 URL 和公开题面提示。标准答案留作本地判分。

首跑顺序是补齐窗口配置、确认 Docker SDK 能连接、准备题目所需工具、启动并记下任务 ID，最后用题目校验器确认结果。

## 1. 进入项目和检查依赖

```powershell
Set-Location 'E:\CTF_AGENT\agent'
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -X utf8 -m web_agent.main --help
```

项目使用 Python 3.13 或更高版本。当前工作区已有 `.venv`。新环境或依赖缺失时，在同一目录用 uv 按锁文件安装。

```powershell
uv --cache-dir '..\.uv-cache' sync --locked --inexact
```

`--inexact` 会保留已单独安装的本地计数依赖。DeepSeek 本地计数的资产准备方法见 4E-2 日志。当前工作区已准备这组资产，缺失时应用会回退到保守估算。 [项目依赖](E:/CTF_AGENT/agent/pyproject.toml) · [本地计数安装说明](E:/CTF_AGENT/agent/web_agent/documents/4E-2_输入计数校准与主模型缓存基线_开发日志.md)

## 2. 补齐模型与上下文配置

编辑 `E:\CTF_AGENT\agent\.env`。保留已有的 `DEEPSEEK_API_KEY`，添加或更新以下配置。首次试跑可用这组默认值。

```dotenv
CONTEXT_WINDOW=100000
CONTEXT_OUTPUT_RESERVE=4096
CONTEXT_TRIGGER_RATIO=0.8
COMPRESSION_RETRY_MESSAGES=12
SUMMARY_MAX_INPUT_TOKENS=16384
SUMMARY_MAX_OUTPUT_TOKENS=2048
```

`CONTEXT_WINDOW` 和 `CONTEXT_OUTPUT_RESERVE` 用于主模型，示例可用输入为 95,904 token，默认到 80% 时尝试压缩。两项 `SUMMARY_MAX_*_TOKENS` 是副模型正常分批的独立预算。正常压缩后仍超过硬上限时，终端会报告紧急压缩及结果。前两项必填，其余可以使用默认值。当前终端里的同名环境变量优先于 `.env`。 [配置模板](E:/CTF_AGENT/agent/web_agent/context.env.example)

检查配置是否读到，命令只打印密钥是否存在。

```powershell
.\.venv\Scripts\python.exe -X utf8 -c "import os; from dotenv import load_dotenv; from web_agent.context_runtime import ContextSettings; load_dotenv('.env'); print('API key configured', bool(os.getenv('DEEPSEEK_API_KEY'))); print('Input budget', ContextSettings.from_environment().input_budget)"
```

## 3. 确认 Docker 与 Chromium

Docker 在首次调用容器工具时连接。计划使用该工具时，先在 Windows 启动 Docker Desktop，等待 Linux 容器引擎就绪。在运行 Agent 的同一个终端检查 Docker CLI 和项目 Python SDK。

```powershell
docker version
.\.venv\Scripts\python.exe -X utf8 -c "import docker; c=docker.from_env(timeout=5); print(c.ping()); c.close()"
```

预期 `docker version` 有 Server 信息，Python 检查返回 `True`。引擎或镜像不可用时，容器工具会返回相应的失败类型。 [工具实现](E:/CTF_AGENT/agent/web_agent/tools/code_exec.py)

若 CLI 能连接而 Python 检查失败，查看当前 Docker context 的端点。

```powershell
docker context show
$dockerEndpoint = docker context inspect (docker context show) --format '{{.Endpoints.docker.Host}}'
$dockerEndpoint
```

确认输出是本机 Docker Desktop 的 `npipe:` 端点后，可在**当前终端**让 Python SDK 使用同一地址，然后重新执行 ping 检查。

```powershell
$env:DOCKER_HOST = $dockerEndpoint.Trim()
.\.venv\Scripts\python.exe -X utf8 -c "import docker; c=docker.from_env(timeout=5); print(c.ping()); c.close()"
```

如需在首跑中使用容器代码执行工具，提前准备它使用的镜像。

```powershell
docker image inspect python:3.10-slim --format '{{.Id}}'
if ($LASTEXITCODE -ne 0) {
    docker pull python:3.10-slim
}
```

浏览器工具在第一次调用时启动无头 Chromium。完整工具验收前，在当前 Python 环境安装 Playwright 对应的浏览器。

```powershell
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -m playwright install --list
```

## 4. 启动第一道题

继续在 `E:\CTF_AGENT\agent` 的终端运行。命令会询问目标 URL 和提示，提示可回车留空。输入结束后，运行图自动推进。

```powershell
$firstRunWatch = [System.Diagnostics.Stopwatch]::StartNew()
.\.venv\Scripts\python.exe -X utf8 -m web_agent.main
$firstRunExitCode = $LASTEXITCODE
$firstRunWatch.Stop()
"本次终端运行耗时 {0:N1} 秒，退出码 {1}" -f $firstRunWatch.Elapsed.TotalSeconds, $firstRunExitCode
```

计时从启动命令开始，包含填写题目和提示的时间。做耗时对照时，可以提前准备下面的参数式命令，用同样的方式计时。

也可以用参数一次性传入。替换示例中的目标和提示后运行，空提示用 `--tip=`。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m web_agent.main 'https://your-authorized-target.example' '--tip=题目公开提示'
```

启动后记下终端打印的**任务 ID**。同一任务的快照、消息和调用记录保存在 `E:\CTF_AGENT\agent\.runtime`，其中 `events.sqlite3` 是事件索引，`blobs\` 保存被引用的内容。生产入口会真实调用模型并产生 API 用量，先前验收脚本的费用限额只适用于该脚本。首跑按自己的时间和费用计划观察终端，需要停下时按 `Ctrl+C`。 [启动与保存入口](E:/CTF_AGENT/agent/web_agent/main.py:146)

## 5. 停止、续跑和判分

人工中断、构图失败或达到上下文保护值后，先处理终端提示的原因，再用原任务 ID 恢复。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m web_agent.main --resume '<任务 ID>'
```

恢复使用原任务的目标和快照。流程已正常结束的任务会直接显示状态，包括正常结束但未解出的任务。要重新跑一遍题目，请启动新任务。若中断发生在一组工具调用内部，整组结果可能还没提交，恢复该节点时部分调用可能重跑。 [恢复入口](E:/CTF_AGENT/agent/web_agent/execution.py)

| 终端表现 | 如何理解 |
| --- | --- |
| `运行结束，任务状态: 完成` | 图发现了符合格式的 flag 候选。用题目校验器或已知答案确认正确性。 |
| `运行结束，任务状态: 未完成` | 图正常结束，本轮未给出它认可的候选。记录最后阶段和结束原因。 |
| `上下文保护计数…当前快照已保存` | 输入触及窗口保护，按任务 ID 查找停止前状态。 |
| `启动或运行失败` | 先核对配置、Docker SDK ping 或工具报错，再决定是否从最近快照恢复。 |
| 工具结果出现 `浏览器初始化失败` | 确认当前虚拟环境已安装 Chromium。修复后从新进程恢复，或启动一轮新任务。 |
| `运行已中断，可使用任务 ID 恢复` | 人工停止，保留最后一个已提交的恢复点。 |

正常结束返回退出码 0，涵盖“完成”和“未完成”。当前判定以 flag 格式匹配为主，首次试跑的正确与否以题目判分为准。 [验证节点](E:/CTF_AGENT/agent/web_agent/graph.py:178)

## 6. 读取首跑指标

结束或暂停后，在 `agent` 目录用任务 ID 读取持久化调用。此命令读取模型调用元数据和最后快照。

```powershell
$env:WEB_AGENT_REPORT_TASK = Read-Host '要查看的任务 ID'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import os
from pathlib import Path
from web_agent.checkpoint import CheckpointStore
from web_agent.event_store import BlobStore, EventStore
from web_agent.model_calls import call_records

thread_id = os.environ["WEB_AGENT_REPORT_TASK"]
runtime = Path(".runtime")
if not (runtime / "events.sqlite3").is_file():
    raise SystemExit("当前目录找不到 .runtime/events.sqlite3")
events = EventStore(runtime / "events.sqlite3", BlobStore(runtime / "blobs"))
checkpoint = CheckpointStore(events).load_latest(thread_id=thread_id)
if checkpoint is None:
    raise SystemExit("找不到该任务 ID 的恢复点")
control = checkpoint.state.get("context_control") or {}
print("latest", "next_node", checkpoint.next_node,
      "success", checkpoint.state.get("success"),
      "epoch", checkpoint.state.get("epoch"),
      "input_count_method", control.get("input_count_method"),
      "stop_reason", control.get("stop_reason"))
total_input = cache_read = known = 0
for row in call_records(events, thread_id):
    result = row.get("result") or {}
    usage = result.get("usage") or {}
    inp, hit = usage.get("input_tokens"), usage.get("cache_read")
    print(row["role"], row["stage"], "epoch", row["epoch"],
          result.get("status", "unfinished"),
          "estimate", row.get("estimated_input"),
          "input", inp, "cache_read", hit, "ms", result.get("elapsed_ms"))
    if row["role"] == "primary" and inp and hit is not None:
        total_input += inp
        cache_read += hit
        known += 1
rate = f"{cache_read / total_input:.2%}" if total_input else "未知"
print("主模型整题加权命中率", rate, "可统计请求数", known)
'@ | .\.venv\Scripts\python.exe -X utf8 -
```

这份汇总包含首轮、阶段切换和摘要切换。判断稳定窗口的复用表现时，再按阶段和 `epoch` 对照相邻请求。若短题的 `epoch` 始终为 0，说明这一轮没有生成新摘要，可先作为基本闭环样本。首跑建议记录任务 ID、总耗时、实际判分、缓存数据、摘要版本变化，以及最早出现的工具错误。 [调用记录](E:/CTF_AGENT/agent/web_agent/model_calls.py:234)
