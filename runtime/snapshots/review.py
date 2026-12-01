"""Record evidence-backed comments about a committed Snapshot for inspection."""

import json
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from web_agent.storage.events import EventRecord, EventStore, EventType
from web_agent.domain.state import Fact
from web_agent.runtime.snapshots.progress import latest_recoverable_snapshot, snapshot_evidence_available


SNAPSHOT_REVIEW_EXTRA = {
    "thinking": {"type": "enabled"},
    "response_format": {"type": "json_object"},
}
SNAPSHOT_REVIEW_GRADES = {"ordinary": "普通快照", "progress": "进展性快照"}
SNAPSHOT_REVIEW_INSTRUCTION = (
    "根据当前快照的已验证事实判断是否取得值得记录的阶段性进展。"
    "只返回 JSON 对象，字段为 progress（布尔值）、fact_ids（依据的事实 ID 数组）、reason（简短理由）。"
    "只引用当前快照提供的 ID。如果 progress 为 true，至少引用一条事实。"
)


def _scan_status_label(status: object) -> str:
    if status == "scanned":
        return "已扫描"
    return "未启用" if status == "disabled" else "状态未知"


def _single_line(value: str) -> str:
    return " ".join("".join(char if char.isprintable() else " " for char in value).split())


def _validate_review(response: BaseMessage, fact_ids: set[str]) -> dict[str, Any]:
    if not isinstance(response, AIMessage) or response.tool_calls or response.invalid_tool_calls:
        raise ValueError("评估回复格式无效")
    if response.response_metadata.get("finish_reason") == "length":
        raise ValueError("评估回复被截断")
    try:
        result = json.loads(response.text)
    except (ValueError, RecursionError) as exc:
        raise ValueError("评估回复不是有效 JSON") from exc
    if not isinstance(result, dict) or set(result) != {"progress", "fact_ids", "reason"}:
        raise ValueError("评估字段不完整")
    progress, references, reason = result["progress"], result["fact_ids"], result["reason"]
    if type(progress) is not bool or not isinstance(reason, str) or not reason.strip():
        raise ValueError("评估结论或理由无效")
    if (
        not isinstance(references, list)
        or any(not isinstance(fact_id, str) or fact_id not in fact_ids for fact_id in references)
        or len(set(references)) != len(references)
        or (progress and not references)
    ):
        raise ValueError("评估引用必须属于当前快照，且进展结论须有依据")
    return result


def record_snapshot_review(
    events: EventStore,
    snapshot: EventRecord,
    facts: Mapping[str, Fact],
    evaluate: Callable[[dict[str, Any]], BaseMessage],
) -> None:
    dedupe_key = f"snapshot-review:{snapshot.event_id}"
    if events.get_by_dedupe_key(thread_id=snapshot.thread_id, dedupe_key=dedupe_key):
        return

    source = events.load_content(snapshot)
    fact_ids = source["fact_ids"]
    previous_snapshots = [event for event in events.iter_events(snapshot.thread_id, end_sequence=snapshot.sequence - 1)
                          if event.event_type == EventType.ROUND_SNAPSHOT]
    observed = events.load_content(previous_snapshots[-1])["fact_ids"] if previous_snapshots else []
    if fact_ids == observed:
        return
    anchor = latest_recoverable_snapshot(events, snapshot.thread_id, before_sequence=snapshot.sequence)
    baseline = events.load_content(anchor)["fact_ids"] if anchor else []

    observations = {
        fact_id: {
            "fact_id": fact_id,
            "summary": facts[fact_id]["summary"],
            "evidence_refs": facts[fact_id]["evidence_refs"],
        }
        for fact_id in fact_ids
    }
    request = {
        "facts": list(observations.values()),
        "added_fact_ids": sorted(set(fact_ids) - set(baseline)),
        "removed_fact_ids": sorted(set(baseline) - set(fact_ids)),
    }
    record: dict[str, Any] = {
        "schema_version": 1, "snapshot_id": snapshot.event_id, "round": source["round"],
        "considered_fact_ids": fact_ids,
    }
    try:
        response = evaluate(request)
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__)
    else:
        try:
            review = _validate_review(response, set(fact_ids))
        except ValueError as exc:
            record.update(status="invalid", diagnostic=str(exc))
        else:
            record.update(
                status="reviewed", progress=review["progress"], reason=review["reason"].strip(),
                evidence=[observations[fact_id] for fact_id in review["fact_ids"]],
                eligible=review["progress"] and snapshot_evidence_available(events, snapshot),
            )
    events.append(
        thread_id=snapshot.thread_id, event_type=EventType.ROUND_SNAPSHOT_REVIEW,
        dedupe_key=dedupe_key, content=record,
    )


def snapshot_review_lines(events: EventStore, thread_id: str) -> list[str]:
    snapshots = []
    reviews = {}
    grades = {}
    for event in events.iter_events(thread_id):
        if event.event_type == EventType.ROUND_SNAPSHOT:
            snapshots.append((event.event_id, events.load_content(event)))
        elif event.event_type == EventType.ROUND_SNAPSHOT_REVIEW:
            review = events.load_content(event)
            reviews[review["snapshot_id"]] = review
        elif event.event_type == EventType.ROUND_SNAPSHOT_REVIEW_GRADE:
            grade = events.load_content(event)
            grades[grade["snapshot_id"]] = grade["grade"]

    lines = []
    previous_scanned_round = None
    previous_facts: set[str] = set()
    rounds_without_additions = 0
    for snapshot_id, snapshot in snapshots:
        round_number = snapshot["round"]
        facts = set(snapshot["fact_ids"])
        if lines:
            lines.append("")
        lines.append(f"第 {round_number} 大轮 · Snapshot {snapshot_id}")
        scan_status = snapshot.get("fact_scan_status")
        lines.append(f"采集 · {_scan_status_label(scan_status)}")
        stats = snapshot.get("fact_scan_stats")
        if stats:
            lines.append(f"采集统计 · 扫描结果 {stats.get('scanned', 0)} 个"
                         f" · 入账 {stats.get('admitted', 0)} 条 · 重复观察 {stats.get('duplicate', 0)} 条")
        if scan_status == "scanned":
            if previous_scanned_round == round_number - 1:
                additions = len(facts - previous_facts)
                rounds_without_additions = 0 if additions else rounds_without_additions + 1
                lines.append(
                    f"事实 · 有效 {len(facts)} 条 · 新增 {additions} 条"
                    f" · 连续 {rounds_without_additions} 大轮无新增"
                )
                if rounds_without_additions == 3:
                    lines.append("复盘提示 · 连续 3 大轮无新增事实")
            else:
                rounds_without_additions = 0
                lines.append(f"事实 · 当前 {len(facts)} 条 · 从此轮建立比较基线")
            previous_scanned_round, previous_facts = round_number, facts
        else:
            lines.append(f"事实 · 当前 {len(facts)} 条")
            rounds_without_additions = 0
            previous_scanned_round = None

        if snapshot_id in grades:
            lines.append(f"复盘等级 · {SNAPSHOT_REVIEW_GRADES[grades[snapshot_id]]}（人工）")
        record = reviews.get(snapshot_id)
        if record is None:
            continue
        if record["status"] == "failed":
            lines.append(f"评估调用失败 · {record['error_type']}")
        elif record["status"] == "invalid":
            lines.append(record["diagnostic"])
        else:
            conclusion = "有阶段性进展" if record["progress"] else "维持普通快照"
            lines.append(f"模型意见 · {conclusion}")
            lines.append(f"理由 · {_single_line(record['reason'])}")
            for item in record["evidence"]:
                refs = ", ".join(item["evidence_refs"])
                lines.append(f"依据 · {item['fact_id']} · {item['summary']} · {refs}")
    return lines or ["该任务暂无已记录的轮末 Snapshot。"]


def _round_snapshot(events: EventStore, thread_id: str, round_number: int) -> EventRecord:
    event = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"round-snapshot:{round_number}")
    if event is None or event.event_type != EventType.ROUND_SNAPSHOT:
        raise LookupError(f"第 {round_number} 大轮暂无已记录的 Snapshot")
    return event


def set_snapshot_review_grade(events: EventStore, thread_id: str, round_number: int, grade: str) -> str:
    label = SNAPSHOT_REVIEW_GRADES[grade]
    snapshot = _round_snapshot(events, thread_id, round_number)
    events.append(
        thread_id=thread_id, event_type=EventType.ROUND_SNAPSHOT_REVIEW_GRADE,
        content={"schema_version": 1, "snapshot_id": snapshot.event_id, "grade": grade},
    )
    return label


def _snapshot_facts(
    events: EventStore, snapshot: EventRecord, checkpoint_id: object,
) -> Mapping[str, Fact]:
    checkpoint = events.get_event(checkpoint_id) if isinstance(checkpoint_id, str) else None
    if (
        checkpoint is None
        or checkpoint.thread_id != snapshot.thread_id
        or checkpoint.event_type != EventType.CHECKPOINT
        or checkpoint.sequence >= snapshot.sequence
    ):
        return {}
    return events.load_content(checkpoint)["state"].get("facts", {})


def snapshot_diff_lines(events: EventStore, thread_id: str, base_round: int, later_round: int) -> list[str]:
    lines = []
    selected = []
    for round_number in (base_round, later_round):
        event = _round_snapshot(events, thread_id, round_number)
        snapshot = events.load_content(event)
        facts = set(snapshot["fact_ids"])
        status = _scan_status_label(snapshot.get("fact_scan_status"))
        lines.append(f"第 {round_number} 大轮 · Snapshot {event.event_id} · 采集 {status} · 有效事实 {len(facts)} 条")
        selected.append((event, snapshot.get("checkpoint_event_id"), facts))

    (base_event, base_ref, base_facts), (later_event, later_ref, later_facts) = selected
    for label, changes, event, checkpoint_id in (
        ("新增", later_facts - base_facts, later_event, later_ref),
        ("退出有效集合", base_facts - later_facts, base_event, base_ref),
    ):
        lines.append(f"{label} · {len(changes)} 条")
        if not changes:
            continue
        details = _snapshot_facts(events, event, checkpoint_id)
        for fact_id in sorted(changes):
            fact = details.get(fact_id)
            if fact is None:
                lines.append(f"  {fact_id} · 详情不可用")
            else:
                refs = ", ".join(fact["evidence_refs"]) or "无证据引用"
                lines.append(f"  {fact_id} · {_single_line(fact['summary'])} · {refs}")
    return lines
