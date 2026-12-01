from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Any,Final,TypeVar,cast

from web_agent.storage.events import EventRecord,EventStore,EventType
from web_agent.domain.state import State

CHECKPOINT_SCHEMA_VERSION:Final=2

CHECKPOINT_STATE_FIELDS:Final[tuple[str,...]]=(
    "target",
    "goal",
    "success",
    "stage",

    "summary",
    "summary_ref",
    "context_control",
    "epoch",
    "rag_context",
    "rag_control",

    "facts",
    "fact_scan_sequence",
    "fact_scan_status",
    "fact_scan_stats",
    "intents",
    "attempts",
    "environment",
    "hints",

    "current_intent_id",
    "graph_revision",
    "last_reason_revision",
    "stall_count",
    "branch_control",

    "tier",
    "recon_iteration",
    "exploit_iteration",
    "round_progress",
    "round_records",
    "findings",
    "attack_plan",
)

def _source_checkpoint(events: EventStore, thread_id: str, checkpoint_event_id: str) -> EventRecord:
    if not isinstance(checkpoint_event_id, str) or not checkpoint_event_id:
        raise ValueError("invalid source checkpoint")
    checkpoint = events.get_event(checkpoint_event_id)
    if checkpoint is None or checkpoint.thread_id != thread_id or checkpoint.event_type != EventType.CHECKPOINT:
        raise ValueError("invalid source checkpoint")
    return checkpoint


@dataclass(frozen=True,slots=True)
class LoadCheckpoint:
    """
       从 EventStore 恢复出的 Checkpoint。

       sequence：
           Checkpoint 在事件流中的位置。

       state：
           不包含 messages 的结构化 State 投影。

       next_node：
           恢复后建议进入的下一个节点。
    """
    event_id:str
    sequence:int
    schema_version:int
    next_node:str | None
    state:dict[str, Any]
    context_ref:str | None= None

T=TypeVar("T")
def _json_clone(value: T) -> T:
    """
      通过 JSON 往返产生深复制，同时验证数据可持久化。

      与 EventStore 中 default=str 不同，这里故意不使用 default=str。

      原因：
      Checkpoint 中如果混入不可序列化对象，
      应立即报错，而不是悄悄变成字符串。
    """
    serialized=json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    restored=json.loads(serialized)
    return cast(T, restored)

def _validate_context_ref(value:object)->str|None:
    """校验从外部输入或JSON中读取的上下文引用"""
    if value is None:
        return None
    if not isinstance(value,str) or not value:
        raise ValueError(
            "checkpoint context_ref must be a str or None"
        )
    return value

class CheckpointStore:

    def __init__(
            self,
            event_store: EventStore,
    ):
        self.event_store = event_store

    def save(
            self,
            *,
            thread_id: str,
            checkpoint_key:str,
            state:State,
            next_node:str | None,
            context_ref:str | None=None,
            round_snapshot_pending: bool = False,
    )->EventRecord:
        """
               保存 Checkpoint。

               checkpoint_key 必须表示一次稳定的逻辑检查点，
               重试时必须保持相同。
        """
        context_ref=_validate_context_ref(context_ref)
        if context_ref is not None:
            self.event_store.blob_store.get_text(context_ref)

        projected_state={
            field:state[field]
            for field in CHECKPOINT_STATE_FIELDS
            if field in state
        }

        payload={
            "schema_version":CHECKPOINT_SCHEMA_VERSION,
            "next_node":next_node,
            "state":_json_clone(projected_state),
            "context_ref":context_ref,
        }
        if round_snapshot_pending:
            round_number = projected_state.get("tier")
            if type(round_number) is not int or round_number < 1 or context_ref is None:
                raise ValueError("a round snapshot requires a positive round and a context reference")
            payload["snapshot_round"] = round_number

        return self.event_store.append(
            thread_id=thread_id,
            event_type=EventType.CHECKPOINT,
            dedupe_key=(
                f"checkpoint:{checkpoint_key}"
            ),
            content=payload,
            metadata={
                "schema_version":(
                    CHECKPOINT_SCHEMA_VERSION
                ),
                "next_node":next_node
            }
        )

    def ensure_round_snapshot(self, *, thread_id: str, checkpoint_event_id: str) -> EventRecord | None:
        """Complete a requested round snapshot after an interrupted checkpoint save."""
        checkpoint = self.event_store.get_event(checkpoint_event_id)
        if checkpoint is None or checkpoint.thread_id != thread_id or checkpoint.event_type != EventType.CHECKPOINT:
            raise ValueError("invalid source checkpoint for round snapshot")
        payload = self.event_store.load_content(checkpoint)
        round_number = payload.get("snapshot_round")
        if round_number is None:
            return None

        state = payload["state"]
        verified = {
            fact_id: fact for fact_id, fact in state.get("facts", {}).items()
            if fact["kind"] == "verified"
        }
        superseded = {fact_id for fact in verified.values() for fact_id in fact.get("supersedes", [])}
        snapshot = {
            "schema_version": 1,
            "round": round_number,
            "checkpoint_event_id": checkpoint.event_id,
            "fact_ids": sorted(verified.keys() - superseded),
        }
        if "fact_scan_status" in state:
            snapshot["fact_scan_status"] = state["fact_scan_status"]
        if "fact_scan_stats" in state:
            snapshot["fact_scan_stats"] = state["fact_scan_stats"]

        return self.event_store.append(
            thread_id=checkpoint.thread_id,
            event_type=EventType.ROUND_SNAPSHOT,
            dedupe_key=f"round-snapshot:{round_number}",
            content=snapshot,
        )

    def load_latest(
            self,
            *,
            thread_id: str,
    )->LoadCheckpoint | None:
        event=self.event_store.get_latest_event(
            thread_id,
            event_type=EventType.CHECKPOINT,
        )
        if event is None:
            return None
        payload=self.event_store.load_content(event)

        if not isinstance(payload,dict):
            raise ValueError(
                "checkpoint payload must be a dict"
            )

        schema_version=payload.get(
            "schema_version"
        )
        if (
            type(schema_version) is not int
            or schema_version not in (
            1,
            CHECKPOINT_SCHEMA_VERSION
        )
        ):
            raise ValueError(
                "unsupported checkpoint schema version: "
                f"{schema_version}"
            )

        next_node=payload.get("next_node")
        if next_node is not None and not isinstance(next_node,str):
            raise ValueError(
                "checkpoint next_node must be str or None"
            )

        state=payload.get("state")
        if not isinstance(state,dict):
            raise ValueError(
                "checkpoint state must be a dict"
            )

        context_ref=None
        if schema_version==2:
            if "context_ref" not in payload:
                raise ValueError(
                    "v2 checkpoint missing context_ref"
                )
            context_ref=_validate_context_ref(
                payload["context_ref"]
            )

        return LoadCheckpoint(
            event_id=event.event_id,
            sequence=event.sequence,
            schema_version=schema_version,
            next_node=next_node,
            state=_json_clone(state),
            context_ref=context_ref,
        )
