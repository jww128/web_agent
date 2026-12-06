# 模型调用接口

生产依赖由 `app/bootstrap.py` 构造；工作流、摘要和复盘使用 `ModelGateway.invoke`。提供方适配位于 `providers/deepseek.py`，请求计数位于 `input_count.py`，既有串行预算位于 `budget.py`。实际落盘投影由 `observability/model_calls.py` 的 `ModelCallRecorder` 负责。

```mermaid
flowchart LR
    A[app.bootstrap] --> P[提供方与工具装配]
    W[工作流 / 上下文预检] --> G[ModelGateway]
    G --> R[ModelCallRecorder]
    R --> B[ApiBudget 预留]
    R --> S[started 事件]
    G --> C[注入的模型调用]
    G --> F[结果或异常记录]
    F --> E[finished 事件]
```

`invoke` 接受 `call`、本次 `messages`、工具和请求选项、线程/阶段标识，以及已有计数结果和可选预算。`call` 是调用方已经绑定参数的模型调用；记录所用的消息、工具、选项必须与它对应。网关不重新绑定模型、不重算业务提示词、不自动重试，也不改变已有预检阈值。

调用顺序为：预留预算并保存请求 → 发布 started → 执行一次 callback → 保存结果并发布 finished → 检查结算阈值。请求或 started 发布失败时不调用模型。异常保留原类型；结束记录失败不能掩盖原停止信号。无标准消息返回或未能发布结束记录时，started 保持未完成，已有预算预留不释放。

`ModelCallRecorder.start / failed / succeeded` 只负责既有事件格式、引用、哈希、过滤和用量投影，不调用模型。隐私字段的内存传递和落盘过滤保持原边界；测试只使用合成占位值。新增观测能力应在该投影接口扩展，不应从运行库恢复受限字段。

6B-3 增加 `observability.http_capture` 只读观测：在已经创建的模型 HTTPX 客户端追加钩子，取得 SDK 序列化完成、准备分派的请求 JSON。Gateway callback 周围的 ContextVar 只用于绑定原有 call_id；callback 结束后只读取已缓存响应，不主动读取流。既有客户端、参数、超时、重试、模型返回和异常语义保持；新增快照先过滤再写 Blob，独立 trace 仅保存引用和状态，不采集认证头或 URL。

请求快照表示“准备分派”，不证明服务端收到。没有 HTTP、流式响应未缓存、非 JSON、过大或采集失败时保持未采集；原始数据不会从旧投影反推。该观测不参与路由、上下文组装、结果复用或恢复，必要的原模型事件仍按原规则发布。

迁移后内部调用使用 `models.gateway.ModelGateway`，旧根目录 `model_calls.py` 已移除。`ApiBudget` 的数值、价格版本标签和串行适用范围保持原实现，本次结构迁移没有更新计费规则，也没有引入并发预算调度。

本地计数资产由 `app.paths.DEFAULT_PATHS.counter_assets` 定位，仍是源码包父目录下 `.runtime/deepseek-v41`；加载和校验仍发生在显式计数器初始化时，导入模块不读取资产。本阶段不提供资产安装器或 wheel 分发配置。
