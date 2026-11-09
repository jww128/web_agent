# DeepSeek 思考模式回传修复

## 首跑故障

侦察和分析完成后，进入下一阶段的第一次主模型请求收到 HTTP 400，服务端要求回传 `reasoning_content`。当时 `epoch=0`。事件库里的请求快照有 6 条历史助手消息，都保存了推理字段，其中 2 条是模型返回的空字符串。用原 SDK 重建请求时，6 条消息的推理字段全部缺失。

[DeepSeek 思考模式协议](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)

## 实现

- 主模型使用 [DeepSeekToolChat](../deepseek_chat.py)。它先调用原 SDK 序列化，再为思考模式且携带工具的请求补齐 `assistant.reasoning_content`。历史助手消息即使没有调用工具，也会按原位置回传推理字段。
- 回传保留原文及空字符串。旧快照缺少该字段时，使用空字符串表示没有可回传的原文。该转换只作用于出站请求，旧快照可继续读取。
- 本地输入计数和实际 HTTP 调用共用 SDK 的 `_get_request_payload`。固定前缀、消息顺序和工具调用 ID 沿用原有序列化结果，副模型继续使用原适配。

## 验证

从 `E:\CTF_AGENT\agent` 运行。当前沙箱的默认 pytest 临时路径不可写，验收将临时目录指定到工作区。

```powershell
$testTemp = Join-Path (Resolve-Path '.runtime') ('pytest-reasoning-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -X utf8 -m pytest -q --basetemp $testTemp web_agent/tests --tb=short
```

- 旧快照续跑回归通过真实 SDK 生成 HTTP 请求，由本地模拟服务检查 JSON。修复前同一用例收到缺少 `reasoning_content` 的 400。修复后，服务收到正确字段，输入计数读取的消息与出站消息逐项一致，图正常结束。覆盖推理原文、原始空字符串、旧快照缺字段和工具结果关联。
- 无工具及明确关闭思考模式的请求通过隔离用例。Web Agent 全量测试为 `272 passed in 30.19s`。
- 只读重放首跑的失败请求，6 个推理字段与快照逐项相等。使用本地 V4.1 编码器，输入计数从 5,240 增至 5,471 token。该数字是本地估算。
- 终端 `--help` 正常。以占位密钥和模拟 Docker 初始化生产服务，确认主模型加载新适配，副模型仍使用原 SDK 类。

## 现场验收

验证过程使用离线模拟，真实 API 的续跑由操作者验收。在原来运行的 `agent` 目录用任务 ID 继续。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m web_agent.main --resume '<任务 ID>'
```
