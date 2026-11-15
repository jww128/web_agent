# Cairn 0.2.1 架构调研笔记

## 本地版本如何运行

Cairn 用 SQLite 持有项目状态。黑板上的 `Fact` 表示已登记的发现，`Intent` 引用一个或多个来源事实，并可指向执行后形成的事实，`Hint` 保存人工提供的提示。服务端提供读写接口和一致性校验，Dispatcher 读取项目、选择任务、管理 Worker 并提交结果。Worker 接收任务输入并返回结构化结果。用同一个 Worker 驱动接口承载启动、分析和执行任务。[架构说明](../../../Cairn-0.2.1/README.md#how-it-works) · [服务端模型](../../../Cairn-0.2.1/cairn/src/cairn/server/models.py#L13) · [Worker 接口](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/workers/base.py#L13)

- **任务来自当前状态。** 调度器优先选择未领取且尚未形成结果的 Intent。没有可派发的 Intent 时，首次分析、Fact 或 Hint 数增加，或者待处理 Intent 由有变无，可触发 Reason。触发依据是进程内保存的计数，Dispatcher 启动时会从项目概况初始化部分计数。[派发逻辑](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L201) · [触发条件](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L618) · [启动初始化](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L772)
- **提交前校验输出。** Dispatcher 解析 Worker 返回的 JSON，将 Reason 的结果识别为完成、产生 Intent、无变更或拒绝。服务端创建 Intent 时检查来源 Fact 是否属于本项目，结项时在同一数据库事务内保存结果 Fact 并更新 Intent。完成项目的接口会保存指向目标的关系及来源事实。服务端校验引用存在性，目标语义由上层判断。[Reason 契约](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/contracts.py#L62) · [任务写入](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/tasks/reason.py#L186) · [Intent 结项](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/intents.py#L122) · [数据库事务](../../../Cairn-0.2.1/cairn/src/cairn/server/db.py#L94) · [项目完成](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/projects.py#L250)
- **执行和观测各有入口。** Worker 心跳管理领取状态，丢失租约时记录失败并尝试取消已关联的进程。结项校验基于 Worker 归属和当前 Intent 状态，结项请求字段未包含独立的执行 ID。导出接口可从相同项目数据生成 YAML 和时间线。时间线按发生顺序显示 Intent 创建、结项、事实来源和项目完成等事件。[心跳](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/runtime/heartbeat.py#L88) · [结项请求](../../../Cairn-0.2.1/cairn/src/cairn/server/models.py#L165) · [事件时间线](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/export.py#L100)

## 建议如何借鉴

| 顺序 | 借鉴点 | 在 Web Agent 中的落点 | 离线验收 |
| --- | --- | --- | --- |
| 先做 | 把协议检查放在真正送出请求的接口 | 沿现有 `primary_request` 和模型适配检查最终序列化后的工具调用与结果配对。保留本地窗口检查，在最终请求处增加脱敏错误分类。Cairn 的思路是集中校验后再提交，其 Worker 协议并未覆盖 DeepSeek 的消息配对规则。 | 模拟一次模型回复调用多个工具，覆盖同进程回传、窗口压缩和 Checkpoint 恢复。核对出站配对、已提交结果复用和错误传播。 |
| 接着做 | 从运行记录生成可复盘时间线 | 复用已有模型事件、工具状态、大轮记录和 Checkpoint。导出节点及轮次、阶段耗时、`finish_reason`、计划是否生成、压缩结果和退出原因等字段。实时控制台继续显示正式回复，分享用的时间线使用工程字段。 | 同一组合成运行记录稳定生成同一份时间线，核对恢复前后顺序和字段过滤。检查无回复、达到输出上限和请求失败能明确区分。 |
| 有更多样本后 | 让新证据和未完成的事项参与轮次判断 | 当前 `State` 和 Checkpoint 已经容纳 `Fact`、`Intent`、`Attempt` 及版本和停滞计数。先在现有图中记录与证据引用关联的观察、计划事项和结果，用它们判断「新增有效事实」「已有事项结项」「本段没有进展」。先观测再决定如何影响重分析时机。 | 空回复、重复结果和重复提交均不增加证据版本。新增有效事实能被下一次分析使用。失败、未知和已确认结果能区分。恢复后统计一致。 |
| 多路径阶段再做 | 结构化计划和有来源的完成判定 | 从单条 `plan` 逐步扩展为带来源、状态和结果引用的多个 Intent。先在一个图内串行执行、核对归档和恢复。平台完成条件由负责人提供，校验结果关联到证据引用后再更新任务状态。 | 用中性样例模拟不同的验收规则，区分候选结果与已经确认的结果。暂停与恢复跨过 Intent 结项后无重复提交。 |

Web Agent 可复用的入口见 [主模型请求](../context.py#L186)、[状态定义](../state.py#L255)、[当前提交流程](../node_persistence.py#L84)、[模型调用结果](../model_calls.py#L214) 和 [大轮记录](./4E-2-4_节点轮数与执行后复盘_开发日志.md)。本阶段建议保留现有 `recon → analyze → exploit` 流程与上下文组装。新增证据记录验证通过后，再讨论动态派发或并发 Worker。心跳等机制适用于实际存在多个执行者的阶段，当前先依靠已有调用标识和 Checkpoint 的提交顺序。

## 多路发散与人工纠偏

### 多路如何产生和收敛

1. **一次 Reason 可以提交多条 Intent。** Reason 接收派发时的图快照、允许引用的 Fact ID、当前未结项的 Intent 和候选数上限。每条候选引用一个或多个来源 Fact。同一 Fact 可以被多条 Intent 引用，服务端以不同 ID 保存。返回结果先校验，数组按提交顺序截到 `max_intents`，然后逐条写入。工作区的 `dispatch.yaml` 每次 Reason 最多接收 2 条，新旧 Intent 可以同时留在项目里。[Reason 输入](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/tasks/reason.py#L91) · [输出校验](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/contracts.py#L62) · [保存 Intent](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/intents.py#L33) · [配置](../../../Cairn-0.2.1/dispatch.yaml#L33)
2. **每个 Explore 领取一条 Intent。** Dispatcher 从未领取且没有结果的候选里选最近创建的一条，领取成功才提交给 Worker。Explore 收到该 Intent 和派发时的图快照。同一项目可派发多项工作，受项目和全局 Worker 容量限制。工作区的 `dispatch.yaml` 对应上限为项目 4、全局 8，实际并发也取决于可用 Worker。候选数量与并行容量分别控制。[选择顺序](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L215) · [领取与执行](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L409) · [Explore 输入](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/tasks/explore.py#L100) · [配置](../../../Cairn-0.2.1/dispatch.yaml#L13)
3. **各路结果汇入同一张图。** 普通结项创建结果 Fact 并关联到该条 Intent。调度器在没有可派发的未领取 Intent 时检查是否要再次 Reason。Fact 或 Hint 增加、未结项数归零等变化可以触发。此检查可能发生在其他已领取的 Intent 仍在运行时，取决于项目容量以及 Reason 是否已被领取。[结项写入](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/intents.py#L122) · [分析派发](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L224) · [触发条件](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L618)

### Cairn 的人工控制及其生效时机

- **加 Hint。** 提示写入项目，在下一次调用拿到的新图快照中可见，也可能触发新的 Reason。已派发 Worker 读取的是此前快照，未领取 Intent 仍优先于 Reason。[Hint 写入](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/hints.py#L10) · [快照](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/tasks/common.py#L57) · [调度顺序](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L215)
- **手工建 Intent。** 界面允许使用选中的 Fact 新建方向，可以交给调度器，也可以由当前操作者领取。未领取的人工和模型 Intent 都按创建时间选取。现有 Intent 接口提供领取、释放和结项，未提供单条取消、重排优先级或改写方向的入口。释放后该条仍可被领取。[界面](../../../Cairn-0.2.1/cairn/src/cairn/server/static/index.html#L3281) · [Intent 接口](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/intents.py#L28)
- **停止整个项目。** 服务器会释放未结项 Intent 的 Worker 归属，并清理 Reason 的领取状态。Dispatcher 在轮询看到项目不再活跃时请求取消运行中的任务。恢复后，旧的未结项 Intent 仍可被派发。[项目状态](../../../Cairn-0.2.1/cairn/src/cairn/server/routers/projects.py#L158) · [取消运行任务](../../../Cairn-0.2.1/cairn/src/cairn/dispatcher/scheduler/loop.py#L759)

### Web Agent 的建议落点

把**模型给出候选**与**编排决定当前方向**分开。第一版可在现有图中保留少量 Intent 串行处理，控制台显示当前 Intent、可选方向以及下一次切换的原因。普通 `Hint` 随后续模型上下文交接。人工切换与停用作用于持久化的 Intent，采用现有 `status`、`priority`、`current_intent_id` 和证据引用。现有状态已经能保存这些字段，当前主图尚未据此派发。[状态定义](../state.py#L69) · [Checkpoint 字段](../checkpoint.py#L22) · [当前图路由](../graph.py#L535)

纠偏的验收点放在工具批次结束或下一批工具派发前的提交边界。人工选定新方向后，旧方向待派发的调用应走可恢复的取消状态并闭合消息组。已派发且结果未知的调用保留未知状态。下一次模型调用使用现有上下文窗口，同时收到已确认的新方向。用合成 A/B 方向验证切换后只派发 B、已记录证据仍可引用、恢复后 B 仍有效且不会重新派发 A 的旧请求。人工控制与有限候选先能验收，实际需要同时执行时再引入 Worker 并发。[现有节点提交](../node_persistence.py#L84) · [恢复入口](../execution.py#L40)

## 调研边界

依据工作区内 Cairn 0.2.1 的说明和源码，以及 Web Agent 的通用接口与开发日志。只做静态核对。没有运行任一项目、读取运行记录或修改实现。上述验收是后续方案。
