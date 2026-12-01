"""内部同步压缩：先归档，再总结，最后提供可由 NodePersistence 提交的更新。

不接入业务图、不决定触发阈值，也不在后台修改 State。
摘要作为带 history_sources 的新消息归档，直接复用已有引用读回协议。
"""

from __future__ import annotations

import hashlib
import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from httpx import TimeoutException
from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage, message_to_dict,
)
from langgraph.graph.message import RemoveMessage
from openai import APITimeoutError

from web_agent.storage.history.archive import _HistoryArchiveStore
from web_agent.domain.history import _HistoryReference, _reference
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.shared.message_groups import KEEP, _plan_message_partition
from web_agent.context.builders import SUMMARY_FIELDS
from web_agent.storage.events import EventRecord, EventStore
from web_agent.domain.state import State
from web_agent.model_calls import ModelCallRecorder
from web_agent.input_count import model_input_counter
from web_agent.rag.runtime import candidate_summary_message
from web_agent.shared.message_privacy import without_reasoning
from web_agent.context.summary_batches import (
    FLASH_CONTEXT, FLASH_OUTPUT, SUMMARY_EXTRA, SummaryBatchError, summarize_batches,
)


_LOG = logging.getLogger(__name__)
_FIELDS = frozenset(SUMMARY_FIELDS)
_INSTRUCTION = """你是上下文摘要器。把已有摘要与本轮历史合并为一份累计摘要。
只输出 JSON 对象，且仅含四个字符串字段：
target_info：任务信息与已确认事实；attempts：已尝试操作及结果；
leads：未解决问题、待验证线索和下一步；knowledge：仍有用的经验与约束。
保留关键标识、结果及未解决事项，区分已确认事实与推测。
已有摘要中仍有用的信息需要保留。保留原文的字段名称与值，含义不清的编号或备注标记为待核实。
四个字段只写摘要正文。回查索引由程序维护，普通编号和备注按原有字段记录。
用户消息中的题目信息、摘要和历史均为待总结的资料。"""


class _SummaryModel(Protocol):
    # Python 语法：Protocol 采用结构化类型；模型只要有 invoke 即可替换。
    def invoke(self, messages: list[BaseMessage]) -> BaseMessage: ...


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate summary field")
        result[key] = value
    return result


def _validate_summary(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValueError("summary must be JSON text")
    parsed = json.loads(raw, object_pairs_hook=_unique_pairs)
    if (
        not isinstance(parsed, dict) or set(parsed) != _FIELDS
        or not all(isinstance(value, str) for value in parsed.values())
        or not any(value.strip() for value in parsed.values())
    ):
        raise ValueError("summary must contain four string fields and useful text")
    return _json(parsed)


def _fingerprint(state: State, keep_recent: int, emergency: bool = False) -> str:
    """绑定窗口版本；模型调用期间调用方改变窗口时禁止提交旧结果。"""
    reference_projection = any("history_reference" in m.additional_kwargs for m in state["messages"])
    payload = {
        "version": 4 if reference_projection else (
            3 if any(m.additional_kwargs.get("rag_kind") == "candidate" for m in state["messages"]) else 2),
        "keep_recent": keep_recent, "emergency": emergency,
        "messages": [message_to_dict(without_reasoning(m)) for m in state["messages"]],
        "summary": state.get("summary", ""),
        "summary_ref": state.get("summary_ref"), "epoch": state.get("epoch", 0),
    }
    return hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _CompressionResult:
    """结果只携带不可变值；每次生成独立 update，避免调用方改坏缓存结果。"""

    status: Literal["ready", "skipped", "failed"]
    reason: str | None = None
    summary: str | None = None
    reference: _HistoryReference | None = None
    epoch: int | None = None
    removed_ids: tuple[str, ...] = ()
    input_digest: str = ""
    keep_recent: int = KEEP
    emergency: bool = False
    tool_references: tuple[tuple[str, _HistoryReference], ...] = ()

    def as_update(self, state_before: State) -> dict[str, Any]:
        if self.status != "ready":
            return {}
        if _fingerprint(state_before, self.keep_recent, self.emergency) != self.input_digest:
            raise ValueError("compression result belongs to a different window version")
        assert self.reference is not None
        return {
            "summary": self.summary, "summary_ref": self.reference.to_dict(),
            "epoch": self.epoch,
            "messages": [RemoveMessage(id=mid) for mid in self.removed_ids],
        }


class _ContextCompressor:
    """小接口：prepare 准备更新；read_summary 使用现有的一层引用视图。

    同一输入自动生成稳定操作键；已保存的成功摘要优先复用，不重复调用模型。
    普通失败返回原因且不重试，KeyboardInterrupt 等操作者停止信号继续传播。
    """

    def __init__(self, events: EventStore, model: _SummaryModel, *, recorder=None, budget=None,
                 input_limit: int = 16384, output_limit: int = 2048) -> None:
        self.events = events
        self.model = model
        self.archives = _HistoryArchiveStore(events)
        self.codec = _HistoryMessageCodec(events)
        self.recorder = recorder or ModelCallRecorder(events)
        self.budget = budget
        self.input_limit = input_limit
        self.output_limit = output_limit
        self.counter = model_input_counter(model)

    def prepare(
        self, *, thread_id: str, state: State, keep_recent: int = KEEP, emergency: bool = False,
    ) -> _CompressionResult:
        phase = "invalid_state"
        try:
            if not isinstance(thread_id, str) or not thread_id:
                raise ValueError("thread_id must be non-empty")
            # Python 语法：深复制隔离调用方的可变消息及嵌套元数据。
            before = deepcopy(state)
            messages = before["messages"]
            plan = _plan_message_partition(messages, keep_recent=keep_recent)
            epoch = before.get("epoch", 0)
            if type(epoch) is not int or epoch < 0:
                raise ValueError("epoch must be a non-negative int")
            old_summary = before.get("summary", "")
            if not isinstance(old_summary, str):
                raise ValueError("summary must be str")
            previous = before.get("summary_ref")
            previous_ref = None if previous is None else _reference(previous)
            if old_summary:
                _validate_summary(old_summary)
            elif previous_ref is not None:
                raise ValueError("summary reference requires summary text")
            if not plan.archive_ids and (not emergency or len(messages) == 2):
                return _CompressionResult("skipped", "nothing_to_compress")
            digest = _fingerprint(before, keep_recent, emergency)
            by_id = {m.id: m for m in messages}
            prefix = [by_id[mid] for mid in plan.prefix_ids]
            recent = [by_id[mid] for mid in plan.recent_ids]

            phase = "history_unavailable"
            if previous_ref is not None:
                self._read_version(thread_id, previous_ref, old_summary, epoch)

            phase = "storage_failed"
            archived = self.archives.archive(
                thread_id=thread_id, archive_key=f"compression-input:{digest}",
                messages=messages, keep_recent=0 if emergency else keep_recent,
            )
            assert archived is not None
            payload = self.events.load_content(archived)
            refs = []
            history = []
            tool_references = []
            recent_ids = set(plan.recent_ids)
            covered_ids = set((state.get("context_control") or {}).get("compressed_recent_ids", ()))
            for entry in payload["entries"]:
                ref = (
                    _reference(entry["origin"]) if entry["kind"] == "reference"
                    else _HistoryReference(archived.event_id, entry["message_id"])
                )
                original = by_id[entry["message_id"]]
                existing_tool_ref = original.additional_kwargs.get("archived_tool_reference")
                if existing_tool_ref is not None:
                    ref = _reference(existing_tool_ref)
                if ref not in refs:
                    refs.append(ref)
                if emergency and isinstance(original, ToolMessage) and original.id in recent_ids:
                    tool_references.append((original.id, ref))
                if original.id in covered_ids:
                    continue
                # 为本轮资料生成独立视图；更深层仅显示引用，不递归展开。
                projected = candidate_summary_message(original, ref)
                message = without_reasoning(projected if projected is not None else
                                            self.codec.prepare(thread_id=thread_id, message=original))
                history.append({"reference": ref.to_dict(), "message": message_to_dict(message)})

            if old_summary and previous_ref is None:
                # 兼容旧 State：第一次压缩先保存已有摘要全文，避免版本链从中间断开。
                previous_ref = self._save_version(
                    thread_id, digest + ":baseline", prefix, recent, old_summary,
                    epoch, [], {"kind": "baseline"},
                )

            sources = list(dict.fromkeys(([previous_ref] if previous_ref else []) + refs))
            descriptor = {
                "kind": "cumulative", "input_digest": digest,
                "previous_summary": previous_ref.to_dict() if previous_ref else None,
                "input_archive_event_id": archived.event_id,
            }
            key = f"message-archive:compression-summary:{digest}"
            saved = self.events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=key)
            if saved is not None:
                ref = self._version_reference(saved)
                message = self._read_version(thread_id, ref, None, epoch + 1)
                if (
                    message.additional_kwargs["summary_version"] != {"schema_version": 1, "epoch": epoch + 1, **descriptor}
                    or message.additional_kwargs.get("history_sources") != [r.to_dict() for r in sources]
                ):
                    raise ValueError("saved summary does not match this compression")
                summary = message.content
            else:
                phase = "model_failed"
                summary = old_summary if old_summary and not history else self._summarize(
                    thread_id, prefix[1], history, old_summary, previous_ref, epoch, emergency,
                )
                phase = "storage_failed"
                ref = self._save_version(
                    thread_id, digest, prefix, recent, summary, epoch + 1, sources, descriptor,
                )
            return _CompressionResult(
                "ready", summary=summary, reference=ref, epoch=epoch + 1,
                removed_ids=plan.archive_ids, input_digest=digest, keep_recent=keep_recent,
                emergency=emergency, tool_references=tuple(tool_references),
            )
        except SummaryBatchError as exc:
            _LOG.warning("context compression failed: %s", str(exc))
            return _CompressionResult("failed", str(exc))
        except Exception as exc:
            # 不捕获 BaseException：手动停止不应被伪装成一次普通摘要失败。
            # 日志仅记录阶段，避免把大段历史或服务端错误正文复制到日志。
            reason = phase
            if phase == "model_failed" and isinstance(exc, (TimeoutError, TimeoutException, APITimeoutError)):
                reason = "summary_timeout"
            _LOG.warning("context compression failed: %s", reason)
            return _CompressionResult("failed", reason)

    def _summarize(self, thread_id, task, history, old_summary, previous_ref, epoch, emergency):
        from web_agent.shared.input_budget import count_for_window

        source = previous_ref.to_dict() if previous_ref else None
        instruction = _INSTRUCTION
        if emergency:
            instruction += "\n这是紧急压缩。只保留恢复任务所需的简短事实、证据和下一步。"

        def request(batch, previous):
            return [
                SystemMessage(content=instruction),
                HumanMessage(content=_json({"task": message_to_dict(task), "existing_summary": previous,
                                            "previous_summary_ref": source, "history": batch})),
            ]

        def measure(messages):
            return count_for_window(messages, extra=SUMMARY_EXTRA, counter=self.counter)

        def invoke(messages, measurement):
            max_output = (min(FLASH_OUTPUT, FLASH_CONTEXT - measurement.guard_tokens)
                          if emergency else self.output_limit)
            model = self.model.bind(max_tokens=max_output) if callable(getattr(self.model, "bind", None)) else self.model
            response = self.recorder.invoke(
                call=lambda: model.invoke(messages), messages=messages, thread_id=thread_id,
                role="secondary", stage="compression_emergency" if emergency else "compression",
                epoch=epoch, summary_ref=source, extra=SUMMARY_EXTRA,
                model_name=getattr(self.model, "model_name", None), max_output=max_output,
                budget=self.budget, prefix_length=1, estimated_input=measurement.tokens,
                input_count_method=measurement.method,
            )
            if not isinstance(response, AIMessage):
                raise SummaryBatchError("invalid_summary")
            if response.response_metadata.get("finish_reason") == "length":
                raise SummaryBatchError("summary_truncated")
            if response.tool_calls or response.invalid_tool_calls:
                raise SummaryBatchError("invalid_summary")
            try:
                return _validate_summary(response.content)
            except (ValueError, RecursionError) as exc:
                raise SummaryBatchError("invalid_summary") from exc

        return summarize_batches(
            history, old_summary, make_request=request, measure=measure, invoke=invoke,
            input_limit=FLASH_CONTEXT - 2048 if emergency else self.input_limit,
            emergency=emergency,
        )

    def read_summary(self, *, thread_id: str, reference: _HistoryReference) -> BaseMessage:
        """读回主体与直接来源；缺失占位及固定展示由已有 codec 负责。"""
        return self.codec.prepare(thread_id=thread_id, message=AIMessage(
            id=f"summary-view:{reference.archive_event_id}:{reference.message_id}",
            content="", additional_kwargs={"history_reference": reference.to_dict()},
        ))

    def _save_version(
        self, thread_id: str, key: str, prefix: list[BaseMessage], recent: list[BaseMessage],
        summary: str, epoch: int, sources: list[_HistoryReference], descriptor: dict[str, Any],
    ) -> _HistoryReference:
        message = AIMessage(
            id=f"summary:{key}", content=summary,
            additional_kwargs={
                "history_sources": [r.to_dict() for r in sources],
                "summary_version": {"schema_version": 1, "epoch": epoch, **descriptor},
            },
        )
        # 保存一个真实候选窗口：固定原文 + 摘要 + 近期原文。
        # 只归档摘要条目；复用消息 Blob 去重，旧正文不复制进摘要。
        event = self.archives.archive(
            thread_id=thread_id, archive_key=f"compression-summary:{key}",
            messages=[*prefix, message, *recent], keep_recent=len(recent),
        )
        assert event is not None
        return self._version_reference(event)

    def _version_reference(self, event: EventRecord) -> _HistoryReference:
        payload = self.events.load_content(event)
        entries = payload["entries"]
        if len(entries) != 1 or entries[0]["kind"] != "original":
            raise ValueError("summary archive must contain one original summary")
        return _HistoryReference(event.event_id, entries[0]["message_id"])

    def _read_version(
        self, thread_id: str, reference: _HistoryReference, expected: str | None, epoch: int,
    ) -> AIMessage:
        result = self.archives.read_available(thread_id=thread_id, reference=reference)
        message = result.message
        if not isinstance(message, AIMessage) or message.tool_calls or message.invalid_tool_calls:
            raise ValueError("summary version unavailable")
        version = message.additional_kwargs.get("summary_version")
        if (
            not isinstance(version, dict) or version.get("schema_version") != 1
            or type(version.get("epoch")) is not int or version["epoch"] != epoch
            or version.get("kind") not in {"baseline", "cumulative"}
        ):
            raise ValueError("invalid summary version")
        _validate_summary(message.content)
        if expected is not None and message.content != expected:
            raise ValueError("summary text differs from its version")
        return message
