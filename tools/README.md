# 工具能力包

`registry/catalog.py` 是装配入口；`packs/` 按能力归类现有实现；`contracts/errors.py` 把框架参数错误转换为既有结果格式；`executors/browser_process.py` 保管浏览器工作进程。纯结果结构继续由 `domain/tool_results.py` 维护。

```text
静态 profile → ToolRegistry → Manifest → factory → 本次装配的工具
                                               ↓
graph → runtime/tool_execution → ToolNode → 工具调用
             ↓
      现有事件 / 快照结果复用
```

## 查询与装配

```python
from web_agent.tools.registry.catalog import ToolRegistry, ToolServices

registry = ToolRegistry()
metadata = registry.list_packs()   # 只读显式列出的 JSON，不导入 factory 或完整 schema
history, knowledge = registry.load_tools("knowledge", ToolServices(events=events, rag=rag))
```

Manifest 固定字段为 `id`、`version`、`summary`、`tools` 和 `factory`。`tools` 是有序名称列表，`factory` 是可信应用代码的 `module:function`。内置清单位于 `BUILTIN_MANIFESTS`，没有目录扫描、自动安装或来自模型输出的任意 import。注册表拒绝重复包 ID、重复工具名称、缺失/多余字段及工厂输出不匹配；未知 ID/名称抛出 `KeyError`，依赖导入和工厂异常原样传播。

`select_profiles(profiles, services)` 先验证整份名称选择，再对本次需要的每个包装配一次，按 profile 顺序返回工具。`registry/profiles.py` 保存现有静态选择，graph 继续拥有阶段路由和可用性规则。同一装配中重复出现的工具共享实例；再次装配创建新工具，不使用跨运行缓存。当前 graph 实例沿用应用的一次线程运行范围；不能把同一个有状态 graph 当作跨任务会话池使用。

knowledge 包始终返回两个固定名称：RAG 开启时绑定其运行时；关闭时第二项是旧调用兼容工具。graph 在关闭状态只对模型开放 `read_history`，旧 Checkpoint 的完成处理仍走原规则。注册表不决定知识调用额度、恢复策略或工作流路由。

## 会话生命周期

浏览器工具通过 `make_browser_tool(session=None)` 装配。默认每个工具拥有独立的惰性会话；装配本身不启动进程。工具释放或解释器正常退出时由 `weakref.finalize` 调用会话的既有 `close` 协议。注入的 `browser_session` 归调用方所有，由调用方管理关闭。超时、未知结果、迟到返回、旧进程退出未确认等协议保持原实现。强制终止解释器的清理以及现场浏览器行为不属于本阶段离线验证结果。

web/code 工厂复制工具对象，使工具元数据不被其他装配修改；具体执行函数保持原样。工厂只在实际选择该包时导入可选依赖，不安装依赖或预热环境。目前延迟粒度是能力包，选择包内任一工具会导入该包声明的全部工具。

当前按源码目录部署，Manifest 随包目录读取。本阶段没有增加 wheel 构建配置；后续若引入安装包分发，应把四份 JSON 纳入 package data，并增加安装产物中的元数据读取检查。

## 扩展位置与兼容

增加能力时，提供 Manifest 和 `create_tools(services)` 工厂，然后显式注册并由 profile 选择；不需要编辑事件记录器、Checkpoint 或运行时结果复用代码。离线扩展例子见 [注册与调用测试](../tests/tools/test_tool_registry.py)。工厂必须按 Manifest 顺序返回完整的 `BaseTool` 集合。

内部导入使用新目录。仅 `tools/http_request.py`、`tools/raw_http_request.py` 保留已确认外部使用的同名属性延迟转发，未承诺旧路径下其他私有符号兼容。没有实现运行中模型选包、热装卸、工具总管、完整 Trace 或查看器。
