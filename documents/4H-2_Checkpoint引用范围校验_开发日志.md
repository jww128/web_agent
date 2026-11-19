# 4H-2 Checkpoint 引用范围校验

## 改动

- `preflight_request` 新增可选的 `checkpoint_event_id`。提供时先验证 Checkpoint 存在、属于指定线程且事件类型正确，再使用其事件序号作为必要引用的包含式上界。省略该参数时，沿用 4H-1 的同线程可读性检查。
- 直接事件引用在读取正文前检查序号。归档引用检查引用所指的归档事件，以及解析到的原始归档事件。两者分别在读取各自的归档内容前检查上界。
- Checkpoint 无效返回 `invalid_checkpoint`。引用晚于 Checkpoint 返回 `reference_outside_checkpoint`，并提供该引用在输入数组中的下标。缺失、跨线程或不可读的引用沿用 `unreadable_reference`。
- 预检和结构化事实入账共用 Checkpoint 标识验证。归档读取的上界参数默认为空，已有调用可以沿用原接口。

## 验证

在 `E:\CTF_AGENT\agent` 使用现有 Python 环境执行导入和空入口检查。

```powershell
@'
from inspect import signature
from web_agent._history_archive import _HistoryArchiveStore
from web_agent.checkpoint import _source_checkpoint
from web_agent.request_preflight import preflight_request
from web_agent.structured_facts import _source_checkpoint as fact_checkpoint

assert fact_checkpoint is _source_checkpoint
assert signature(preflight_request).parameters['checkpoint_event_id'].default is None
assert signature(_HistoryArchiveStore.read_available).parameters['end_sequence'].default is None
assert preflight_request({}, input_budget=1).reason == 'invalid_request'
print('preflight and archive imports, optional parameters, and empty entry check passed')
'@ | .\.venv\Scripts\python.exe -B -
git -C web_agent diff --check
```

模块导入、共享校验引用、可选参数默认值和空入口检查均通过。`git diff --check` 通过。带完整请求的序号边界与归档引用用例留待后续验证。
