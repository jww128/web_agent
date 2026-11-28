"""Pure message partitioning and serialized tool-pair validation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from langchain_core.messages import AIMessage, BaseMessage, BaseMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph.message import RemoveMessage

KEEP=12

def _validate_tool_pairs(messages: Sequence[dict]) -> None:
    """Require one tool result for every serialized call ID within its group."""
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("工具调用与结果未完整配对：存在重复或无对应调用的结果")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("工具调用与结果未完整配对：调用组缺少结果")
        calls = message.get("tool_calls") if message["role"] == "assistant" else None
        if calls:
            ids = [call.get("id") for call in calls]
            if any(not isinstance(call_id, str) or not call_id for call_id in ids) or len(set(ids)) != len(ids):
                raise ValueError("工具调用与结果未完整配对：调用标识为空或重复")
            pending.update(ids)
    if pending:
        raise ValueError("工具调用与结果未完整配对：调用组缺少结果")

@dataclass(frozen=True, slots=True)
class _MessagePartition:
    """当前窗口的内部划分计划；消息 ID 不是数据库事件引用。

    这里只保存字符串元组，不持有可变消息对象。固定区与近期区可用于后续
    构建运行窗口，待归档区仍需由后续流程绑定原文引用并完成持久化。
    """

    prefix_ids: tuple[str, ...]
    recent_ids: tuple[str, ...]
    archive_ids: tuple[str, ...]

    @property
    def retained_ids(self) -> tuple[str, ...]:
        # Python 语法：property 提供只读派生属性；元组相加不会修改原值。
        return self.prefix_ids + self.recent_ids

def _plan_message_partition(
    messages: Sequence[BaseMessage],
    *,
    keep_recent: int = KEEP,
) -> _MessagePartition:
    """只划分已完成合并的 State.messages，不修改、摘要或删除消息。

    输入以初始 SystemMessage、初始 HumanMessage 开头，两者固定保留。
    其余消息中至少保留末尾 keep_recent 条；切分位置落入调用关联组时，
    向前扩展到发起消息。多个结果可乱序返回，尚未完成的组只允许在末尾。

    消息必须具有唯一且非空的 ID。更新指令、流式片段、孤立结果及交错的
    未完成调用均拒绝处理，避免猜测缺失数据。计划仅适用于本次输入窗口。
    """
    if type(keep_recent) is not int:
        raise TypeError("keep_recent must be an int")
    if keep_recent < 0:
        raise ValueError("keep_recent must be non-negative")
    if not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence")

    # 仅固定序列成员，不复制或重写消息内容，也不分配新的消息 ID。
    window = tuple(messages)
    ids: list[str] = []
    seen: set[str] = set()
    for message in window:
        if not isinstance(message, BaseMessage):
            raise TypeError("messages contains a non-message")
        if isinstance(message, (RemoveMessage, BaseMessageChunk)):
            raise TypeError("planner requires complete messages, not updates or chunks")
        if not isinstance(message, (SystemMessage, HumanMessage, AIMessage, ToolMessage)):
            raise TypeError(f"unsupported message type: {type(message).__name__}")
        message_id = message.id
        if not isinstance(message_id, str) or not message_id:
            raise ValueError("every message must have a non-empty id")
        if message_id in seen:
            raise ValueError(f"duplicate message id: {message_id}")
        seen.add(message_id)
        ids.append(message_id)

    if (
        len(window) < 2
        or not isinstance(window[0], SystemMessage)
        or not isinstance(window[1], HumanMessage)
    ):
        raise ValueError("initial system and task messages must form the prefix")

    # 固定前两条不占用近期配额，短窗口则完整保留。
    cut = max(2, len(window) - keep_recent)
    group_start: int | None = None
    pending: set[str] = set()

    for index in range(2, len(window)):
        message = window[index]
        if pending:
            if not isinstance(message, ToolMessage):
                raise ValueError("unfinished tool call must be followed by its results")
            if message.tool_call_id not in pending:
                raise ValueError("unexpected or duplicate tool result")
            pending.remove(message.tool_call_id)
            if not pending:
                # 组的索引区间为 [group_start, index + 1)。
                if group_start is not None and group_start < cut <= index:
                    cut = group_start
                group_start = None
        elif isinstance(message, ToolMessage):
            raise ValueError("tool result has no matching call")
        elif isinstance(message, AIMessage) and message.tool_calls:
            call_ids = [call.get("id") for call in message.tool_calls]
            if any(not isinstance(call_id, str) or not call_id for call_id in call_ids):
                raise ValueError("every tool call must have a non-empty id")
            if len(set(call_ids)) != len(call_ids):
                raise ValueError("duplicate tool call id in one message")
            # 经运行时校验后，过滤表达式也让静态类型检查器识别 set[str]。
            pending = {call_id for call_id in call_ids if isinstance(call_id, str)}
            group_start = index

    if group_start is not None:
        # 末尾未完成组整体留在近期区；待结果返回后再重新生成计划。
        cut = min(cut, group_start)

    # Python 语法：切片保留输入顺序；三个区互不重叠且覆盖全部消息。
    return _MessagePartition(
        prefix_ids=tuple(ids[:2]),
        recent_ids=tuple(ids[cut:]),
        archive_ids=tuple(ids[2:cut]),
    )
