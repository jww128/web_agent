# 6B-3 原始 JSON 流水展示开发日志

日期：2026-12-06。基线：`2702814`。目录：`E:\CTF_AGENT\agent\web_agent`，在 `main` 直接开发并本地提交；负责人指定提交信息为 `6B-3`，不建分支、不推送。

## 1. 本次授权范围

负责人已接管前面收集的四项上下文/图流程问题，本次只完成控制台原始数据展示与所需观测采集。不修复工具集切换、前缀缓存、输出预算、截断分流、空历史消息或 analyze 临时消息；不改业务提示词、路由、上下文组装及模型参数。

经 grilling 确认：主区域单列按时间连续排列；每次调用仅有三个完整展开的部分：

1. 完整发送上下文，包括工具定义；发送 JSON 就展示 JSON。
2. 模型返回；保留此前截断、空返回、格式异常等说明，原有可读取数据仍完整展示。
3. 当前调用产生的工具结果；第一部分原有工具历史完整保留，不做去重省略。

没有折叠、短预览、自动摘要、字段卡片转换或新增视觉设计。已有启动/结束按钮、当前任务跟随、历史手动选择、调用对照及流程图占位继续保留。

## 2. 为什么新增观测采集

旧记录仅保存应用组装层消息引用、工具 schema 和参数投影，没有实际出站 HTTP JSON。只改页面无法把它变成一手请求，尤其 SDK 在 `_get_request_payload` 之后还会做字段转换、extra_body 根层覆盖合并和序列化。

本次在已经创建的模型 HTTPX 客户端追加观测钩子，取得其准备分派时的 `request.content`。没有替换客户端或 transport，也不改变参数、连接池、超时、重试、代理、已有钩子和模型 callback 的结果。主模型与 summarizer 都安装一次，绑定后的模型复用原客户端。

响应钩子不读取响应流，只在当前调用的内存 collector 中保存 Response 关联；callback 返回或抛错后，仅查看已有缓存 `response.content`，绝不调用 `read/aread`。普通非流式成功响应可取得 SDK 解析前 JSON；非成功 HTTP 响应沿用既有错误留存边界，仅存状态码及错误类别，不新增可能回显请求或凭据的错误正文。流式/未缓存、非 JSON、过大、调用前失败或未经过该客户端时明确保持未采集。

这里的准确名称是“实际 HTTP JSON（按既有规则过滤）”，不是包含认证信息的逐字节网络报文，也不能证明服务端收到。原请求/响应的受限字段仍按现有边界过滤；不采 headers、完整 URL、query 或认证信息，不保存未过滤原始 bytes，不恢复历史受限字段。

## 3. 实际结构与改动

```mermaid
flowchart LR
  SDK[现有 SDK / HTTPX 客户端] --> Hook[请求钩子与响应关联]
  Gateway[Gateway 原有 callback] --> Scope[只读观测 scope / call_id]
  Scope --> Hook
  Hook --> Public[过滤后的 JSON Blob]
  Public --> Trace[独立 trace 引用与状态]
  Trace --> Query[原始记录只读分页]
  Query --> Feed[单列流水：发送 / 返回 / 工具结果]
```

| 文件 | 改动 |
| --- | --- |
| `observability/http_capture.py` | 钩子安装、ContextVar 调用关联、每次 HTTP 尝试快照、过滤先于落盘、仅缓存响应读取、失败不影响 callback |
| `models/gateway.py` | 在已发布 started 的原 callback 周围建立观测 scope；保留原返回、异常和必要持久化顺序 |
| `app/bootstrap.py` | 在原模型构造后追加观测钩子，模型对象、参数及返回容器保持 |
| `observability/view.py` | 新增完整记录索引、快照读取和原文工具结果；旧记录/未采集明确标注为投影；损坏开始记录保留占位 |
| `app/viewer/server.py` | 固定只读路由、`records.js` 静态白名单和版本标识 |
| `app/viewer/static/records.js` | 三部分连续展开、完整分页、原样 JSON、逐次 HTTP 尝试、结果增量更新和部件独立错误提示 |
| `app/viewer/static/app.js`、`index.html`、`app.css` | 移除左侧点选详情，接入单列流水；只增加原文换行与滚动必需样式 |
| `tests/observability/test_http_capture.py` | 使用真实 SDK 序列化及模拟 transport、新临时存储检查快照与无副作用契约 |
| `tests/observability/test_console_ui.cjs` | 按新展示契约更新断言，保留控制/历史/滚动/比较/返回分类验证 |

`detail.js` 和旧查询接口继续保留兼容，新的主页面不加载折叠详情组件。

## 4. 关联、持久化与失败语义

- scope 使用原有 `thread_id/call_id`，通过 ContextVar 关联本次钩子；不通过“最近一次调用”猜测。同步、异步钩子均支持；自定义原生线程未传播上下文时不采集，不串到父调用。
- 同一个 call_id 的多次 HTTP 尝试分别编号，保持各次请求和响应，不合并成虚构请求；重复使用同一 Request 对象也按尚未关联的尝试匹配。
- 只向原 Blob 存储增加过滤后 JSON。独立 trace 保存 `http_request/http_response` 的引用、尝试序号、状态及过滤标记，不在 trace JSON 中重复保存正文。
- 没有 HTTP 观测不能判定是缓存命中，可能是缓存、旧进程、调用前失败或不支持的客户端。已识别客户端私有适配点不兼容时跳过采集；源码核对的本机版本为 HTTPX 0.28.1、OpenAI 2.47.0、langchain-openai 1.4.0、langchain-deepseek 1.1.0。
- 请求准备和已缓存响应不替代原 started/finished、Checkpoint 或工具结果提交。观测写入失败仅记录错误类别，原 callback 的结果、异常、预算和恢复契约保持。
- 非 JSON、过大、未缓存或未观察到响应有独立状态，不把原始前缀冒充完整 JSON。单快照及只读 Blob 上限 32 MiB；长文本读取每页 20,000 字符。

## 5. 查询与页面行为

| GET 路径 | 用途 |
| --- | --- |
| `/api/records?thread_id&after` | 按持久化顺序返回调用开始记录，每页 100 条，含时间/序号；不可读取项也占位并推进游标 |
| `/api/raw?thread_id&call_id&part&attempt&offset` | 原始请求/响应 JSON、来源、采集状态、尝试列表及正文页 |
| `/api/raw-tool?thread_id&call_id&index&offset` | 从本次已记录模型响应的精确工具声明出发，校验原工具结果并保留原文/JSON |

新接口复用 Host/Origin、当前活跃会话守卫、只读存储、引用完整性、分页及 CSP。不接受任意路径或 Blob 引用。

快照可用时直接显示存储的 JSON 字符串；消息内容、工具定义、有效工具协议字段、最终参数都在第一部分，不再转成可读字段卡片。历史没有快照时显示“仅组装层记录，未采集原始 HTTP JSON”，并把已有完整投影展开；模型响应回退同样标明是原有响应记录，不冒充 HTTP 快照。某一部分不可读取，不阻止另外两部分展示。缺失或超限会明确标注，不宣称完整。

新调用追加到已展开流水底部，不重建旧请求区域；工具结果晚到时更新其所属记录。上滚关闭跟随，轮询保留阅读位置。完成任务仍不自动读取；历史列表和正文需要手动操作。调用对照继续沿用原用途，不参与上下文或执行。

## 6. 离线验证与失败处理

执行前检查收集、导入和 fixture。新增 `tests/run_6b3_offline.py`，继承 6B-2 并增加一个显式模块，共 43 个模块。继续拦截真实网络、浏览器、外部进程、dotenv、实际任务记录和模型资产；没有读取 `.env`、实际请求/响应或内部推理，也没有启动真实服务。

```powershell
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_6b3_offline.py --group observability
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_6b3_offline.py --group app
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_6b3_offline.py --group architecture
E:\CTF_AGENT\agent\.venv\Scripts\python.exe -B tests/run_6b3_offline.py
node --check app/viewer/static/app.js
node --check app/viewer/static/records.js
node --test tests/observability/test_console_ui.cjs
```

实际结果：

| 检查 | 结果 |
| --- | --- |
| 首轮观测专项 | `1 failed, 95 passed in 10.19s`；失败发生在测试事件循环初始化，而非模型请求 |
| 修订隔离测试后的观测专项 | `96 passed in 10.29s`；后续增加原生线程无上下文用例并由完整套件覆盖 |
| app 专项 | `89 passed in 3.06s` |
| 架构门禁 | `20 passed in 3.82s` |
| 完整 Python 隔离白名单（补充非成功响应留存边界前） | `847 passed in 223.62s (0:03:43)` |
| 最终观测专项（含非成功 HTTP 响应正文不新增落盘） | `98 passed in 9.89s` |
| 最终前端合成 DOM | `20 passed`，`138.705ms` |
| Python 语法 | 8 个变更/新增文件通过 AST 与文本 compile，无导入和 pyc |
| JavaScript 语法 | `app.js`、`records.js` 检查通过 |
| 文档链接与 Git 空白 | 6 份文档的 53 个本地相对链接目标存在；`git diff --check` 通过 |

首轮失败原因：Windows `asyncio.run` 为事件循环创建内部 socketpair，触发既有网络连接隔离。没有放开限制；改为直接驱动不挂起的异步钩子，在两个独立 ContextVar 环境中交错调用并检查关联，不运行事件循环、不读网络。之后专项和完整套件通过。

完整回归后补充非成功 HTTP 响应的留存边界及对应合成断言，并通过最终观测专项和前端检查；没有重复运行完整套件。其余改动仅为交付文档。工作流、上下文、runtime、domain、shared 和工具目录无本次变更。

合成验证涵盖：实际 SDK extra_body 覆盖后的最终 JSON、客户端设置不变、原钩子与幂等安装、先过滤后落盘、不主动读流、同步/异步关联、多尝试及相同 Request、无上下文不串调用、观测失败不改变响应、原异常传播、非 JSON/过大状态、原始快照优先与投影回退、跨线程拒绝；前端完整 JSON/长分页/所有记录、历史工具不省略、结果晚到、部件错误隔离、返回状态、文本安全、上滚位置、历史手动读取、控制和比较。

## 7. 待负责人验收

1. 重启 console、刷新浏览器，确认 6B-3 单列流水，每次调用仅三个部分且全部展开。已启动的旧 Agent 不必因此中断。
2. 下一次正常启动 Agent 后，新模型进程才会安装采集钩子。旧进程/旧记录不会产生或补造原始快照；确认页面能区分一手 HTTP JSON 与原有投影。
3. 核对自己的请求 JSON 中消息、工具 schema 和参数；模型返回的原始 JSON 与截断/空返回提示；本次工具结果与输入中历史结果同时保留。
4. 检查长 JSON 完整性、记录追加、上滚阅读、迟到结果和历史选择；浏览器视觉、实际 SDK 服务与现场任务行为未代验。

前面四项上下文与图流程问题仍由负责人处理，本次没有实施。操作说明见 [页面手册](./6B_本机页面_使用手册.md)。
