# 测试维护与离线验证

6B-3 使用 `tests/run_6b3_offline.py`，继承 6B-2 并新增 `observability/test_http_capture.py`，共 43 个显式模块。模拟 HTTPX transport 驱动真实 SDK 序列化，检查最终请求 JSON、既有客户端设置、过滤、响应不抢读、异常与调用隔离。异步钩子直接驱动并在独立 ContextVar 环境验证，不启动 Windows 事件循环或放开套接字限制。前端原有测试文件已按新契约改为单列流水验证，旧的点击详情/折叠来源断言不再适用；控制、历史选择、比较、滚动和返回状态仍覆盖。

6B-2 使用 `tests/run_6b2_offline.py`，继承 6B-1 并新增 `observability/test_display.py`，共 42 个显式模块。新增用例使用中性消息、模拟模型和新的临时存储，验证精确工具关联、正文分页、不可变来源版本和只读接口。`--group observability` 运行专项；完整检查省略分组。前端仍使用 `node --test tests/observability/test_console_ui.cjs`，覆盖长正文自动加载、纯正文显示、来源查看、两类时间线和运行中更新，不启动浏览器。

6B-1 使用 `tests/run_6b1_offline.py`，沿用 6B 的 41 个显式模块，新增检查归入现有 launcher/console 测试文件。示例：`python -B tests/run_6b1_offline.py --group app` 或 `--group observability`；完整检查省略分组。启动器、进程及 HTTP 服务均注入模拟依赖，仅在新建临时目录写入合成登记；页面提交、双停止按钮、重复点击和 Hint 占位用下述 Node DOM 用例检查。

6B 使用 `tests/run_6b_offline.py`，继承 6A 白名单并增加 `observability/test_console.py`。例如 `python -B tests/run_6b_offline.py --group observability`；完整检查省略分组。HTTP 在纯函数请求分派处检查，不绑定端口；前端单独执行 `node --test tests/observability/test_console_ui.cjs`，使用合成 DOM，不启动浏览器或网络。真实视觉和现场兼容由负责人验收。

6A 统一启动阶段使用 `tests/run_6a_offline.py`，复用下述收集前隔离，显式选择 5B-5 白名单和新增的 `app/test_launcher.py`。例如 `python -B tests/run_6a_offline.py --group app`；完整检查省略 `--group`。新增用例只使用模拟进程、模拟协议及新的临时管理记录，不调用 Windows 进程接口、真实服务或实际任务存储。

从 `web_agent/` 目录执行以下命令。解释器沿用现有 agent 环境，脚本把当前 worktree 的包放到搜索路径首位，并在收集前安装隔离。不要用无白名单的整库 pytest 替代该入口。

```powershell
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_5b5_offline.py --collect-only
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_5b5_offline.py
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_5b5_offline.py --group architecture
```

`--group` 支持 app、architecture、context、domain、models、observability、rag、runtime、storage、tools。`runtime` 包括 rollback 和 snapshots 子目录。`--baseline` 仅选择最早的七个上下文/存储回归文件。以上入口按文件路径直接执行，不使用 `python -m tests...`。

## 文件归属

| 目录 | 内容 |
| --- | --- |
| `app/` | 注入依赖的 CLI、配置校验、资源路径和装配 |
| `architecture/` | 导入方向、无环依赖、迁移契约和测试布局门禁 |
| `context/`、`storage/` | 上下文、预算、压缩、事件/快照/归档和格式兼容 |
| `domain/`、`models/`、`observability/` | 纯数据、模型调用生命周期及事件投影 |
| `rag/` | 模拟查询、版本、选择、分页、恢复和交付闭环 |
| `runtime/` | 事件提交、恢复、事实与状态；`rollback/`、`snapshots/` 分别维护回退和快照 |
| `tools/` | 模拟注册与工厂、浏览器会话协议、合成结果分类与归档 |
| `support/` | 共享合成模型、临时存储构造、静态源码检查和离线入口实现 |
| `fixtures/` | 中性合成兼容样本、结构指纹和迁移前测试清单 |
| `manual/` | 负责人单独审查的子进程、现场依赖及操作实现相关用例 |

根目录保留五个阶段驱动、测试收集配置和原 `eval_*.py`。eval 文件未导入、未运行。`题目实测/` 保持原样，不属于源码检查或离线收集范围。

40 个旧测试模块的对应关系见 [迁移映射](support/migration_5b5.json)。旧阶段日志中的平铺路径和自定义 runner 片段反映当时提交，查历史实现应使用对应 Git 提交；当前维护命令以本页为准。`run_5b1_offline.py` 至 `run_5b4_offline.py` 保留各自的文件选择，调用同一隔离实现，不代表复现旧提交的运行环境。

## 收集与运行边界

[suites.py](support/suites.py) 显式列出每阶段文件，5B-5 为 39 个模块。默认收集配置排除 manual、eval 和实际记录目录；它只是防止误收集，完整隔离仍由 [offline.py](support/offline.py) 提供。

隔离入口关闭 pytest 插件自动发现，拦截网络连接、外部进程、生产服务构造、dotenv 和计数资产加载，拒绝读取运行目录与凭据文件，拒绝导入 manual/eval 和真实浏览器、容器等依赖。每次执行创建新的 worktree 内临时目录，绝不复用现场数据库或 Blob。这是经审核测试的防误用边界，不是对任意不可信 Python 代码的安全沙箱。

前一阶段被 deselect 的四项子进程检查现在位于 `manual/test_entry_process.py`，不再进入离线白名单。`manual/test_model_calls.py` 依赖 eval 报告代码；两个旧工具测试模块包含现场依赖或具体操作实现检查。manual 不等同于全部联网，但均未获得本阶段离线执行资格。通用结果分类与归档的两项合成检查已单独归入 `tools/test_tool_results.py`。其余负责人验收用例仅保留源码，不能把未运行项写成通过。

## 新增与迁移测试

先审查导入、fixture、被测入口及副作用，在对应职责目录加入用例，并明确登记到当前阶段白名单。可复用的中性数据和依赖构造放入 `support/`，测试模块之间不相互导入。新的 fixture 应使用模拟依赖和 pytest 临时目录；未知外部执行结果不通过重放确认。

架构检查只读取显式生产目录与明确列出的测试目录，不递归扫描实际记录。迁移前清单按 `6ab2d51` 固定原测试函数与断言；其中四个导入门禁因目录加深调整了枚举方式，保留名称/归属检查，其余函数除导入语句外校验 AST 指纹。需要有意修改旧断言时，先说明契约变化及对应验证，不以重新生成指纹掩盖行为变化。

执行结果及未验收项见 [5B-5 开发日志](../documents/5B-5_测试分类与最终交付_开发日志.md)。
