"""4E-2 离线回放及开发期真实验收入口。加 --live 才发起付费请求。"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, messages_from_dict, message_to_dict
from langchain_deepseek import ChatDeepSeek

from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.context.builders import build_context
from web_agent.shared.input_budget import count_for_window
from web_agent.tools.packs.knowledge.history import make_history_tool
from web_agent.storage.events import BlobStore, EventStore
from web_agent.models.input_count import load_deepseek_counter
from web_agent.models.input_count import model_input_counter
from web_agent.models.budget import ApiBudget
from web_agent.models.gateway import ModelGateway
from web_agent.observability.model_calls import call_records
from web_agent.observability.model_calls import digest
from web_agent.tests.eval_context_live import DEFAULT_DIRECTORY, MODEL, THREAD, fixtures


SCOPE = "4E-2"
REPORT_NAME = "4E-2-input-count-report.json"
LIVE_OPTIONS = {"thinking": {"type": "enabled"}, "response_format": {"type": "json_object"}}
MAX_OUTPUT = 1024


def _payload(events, codec, row, sdk):
    saved = json.loads(events.blob_store.get_text(row["request_ref"]))
    messages = messages_from_dict([
        json.loads(events.blob_store.get_text(ref)) for ref in saved["message_refs"]
    ])
    messages = [codec.prepare(thread_id=THREAD, message=message) for message in messages]
    original = {**saved, "messages": [message_to_dict(message) for message in messages]}
    del original["message_refs"]
    if digest(original) != row["request_hash"]:
        raise ValueError("恢复请求和原始哈希不一致")
    options = saved["extra"] or {}
    if row["role"] == "secondary" and "thinking" not in options:
        # 4E-1 摘要调用未写入 extra，验收客户端当时显式设置 disabled。
        options = {**options, "thinking": {"type": "disabled"}}
    return sdk._get_request_payload(messages, tools=saved["tools"], extra_body=options)


def replay_counts(events, sdk):
    count = load_deepseek_counter()
    codec = _HistoryMessageCodec(events)
    rows = []
    for row in call_records(events, THREAD):
        if (row.get("budget") or {}).get("scope") is not None:
            continue
        actual = ((row["result"] or {}).get("usage") or {}).get("input_tokens")
        if not actual:
            continue
        payload = _payload(events, codec, row, sdk)
        started = time.perf_counter()
        tokens = count(payload)
        rows.append({
            "call_id": row["call_id"], "role": row["role"], "stage": row["stage"],
            "old": row["estimated_input"], "count": tokens, "actual": actual,
            "error": tokens - actual, "elapsed_ms": (time.perf_counter() - started) * 1000,
        })
    return rows


def live_metrics(events, sdk):
    codec = _HistoryMessageCodec(events)
    previous = None
    rows = []
    for row in call_records(events, THREAD):
        if (row.get("budget") or {}).get("scope") != SCOPE:
            continue
        result = row["result"] or {}
        usage = result.get("usage") or {}
        payload = _payload(events, codec, row, sdk)
        messages = payload["messages"]
        group = "first"
        if previous is not None:
            last_row, last_messages = previous
            if last_row["fixed_prefix_hash"] == row["fixed_prefix_hash"] and last_row["epoch"] != row["epoch"]:
                group = "summary_switch"
            elif (
                last_row["stage"] == row["stage"]
                and last_row["epoch"] == row["epoch"]
                and last_row["stable_prefix_hash"] == row["stable_prefix_hash"]
                and last_row["tools_hash"] == row["tools_hash"]
                and len(messages) > len(last_messages)
                and messages[:len(last_messages)] == last_messages
            ):
                group = "warm_append"
        rows.append({
            "call_id": row["call_id"], "group": group, "epoch": row["epoch"],
            "status": result.get("status", "unfinished"),
            "estimate": row["estimated_input"], "method": row.get("input_count_method"),
            "actual": usage.get("input_tokens"), "cache_read": usage.get("cache_read"),
            "output": usage.get("output_tokens"), "elapsed_ms": result.get("elapsed_ms"),
            "reserved_cny": row["budget"]["reserved_cny"], "upper_cny": result.get("charged_upper_cny"),
        })
        previous = (row, messages) if result.get("status") == "succeeded" else None
    groups = {}
    for name in ("first", "summary_switch", "warm_append", "whole_sample"):
        population = [row for row in rows if name == "whole_sample" or row["group"] == name]
        paired = [row for row in population if row["actual"] and row["cache_read"] is not None]
        total_input = sum(row["actual"] for row in paired)
        read = sum(row["cache_read"] for row in paired)
        groups[name] = {
            "attempts": len(population), "known_calls": len(paired),
            "input_tokens": total_input, "cache_read": read,
            "cache_rate": read / total_input if total_input else None,
        }
    return {"calls": rows, "groups": groups}


def run_live(events, budget, directory):
    from dotenv import dotenv_values

    key = dotenv_values(Path(__file__).resolve().parents[2] / ".env").get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("缺少 DEEPSEEK_API_KEY")
    model = ChatDeepSeek(
        model=MODEL, api_key=key, base_url="https://api.deepseek.com",
        max_tokens=MAX_OUTPUT, max_retries=0, timeout=45,
    )
    history = make_history_tool(events)
    bound = model.bind_tools([history]).bind(extra_body=LIVE_OPTIONS)
    counter = model_input_counter(bound)
    if counter is None:
        raise RuntimeError("本地计数不可用，真实复测停止")
    observer = ModelGateway(events)
    prior = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    state = fixtures("count-" + uuid.uuid4().hex[:12])
    state["messages"] = state["messages"][:2] + state["messages"][-12:]
    config = {"configurable": {"thread_id": THREAD}}
    for round_index, prompts in enumerate((
        ("当前蓝箱编号与期限是什么？", "待处理事项是什么？", "把期限和待办整理成两项。", "用一句话说明先处理什么。"),
        ("用 read_history 查看当前摘要引用，核实最新交付期限。", None, "给出更新后的交付安排。", "把仍未解决的事项列成一项。"),
    )):
        version = prior["rounds"][round_index]
        state.update(epoch=version["epoch"], summary=json.dumps(version["summary"], ensure_ascii=False),
                     summary_ref=version["summary_ref"])
        state["messages"] = state["messages"][:2] + state["messages"][-12:]
        for prompt in prompts:
            if prompt:
                state["messages"].append(HumanMessage(content=prompt + " 只返回简短 JSON。"))
            elif state["messages"][-1].type != "tool":
                state["messages"].append(HumanMessage(content="确认有效期限。只返回简短 JSON。"))
            messages = build_context(state)
            measurement = count_for_window(messages, [history], LIVE_OPTIONS, counter=counter)
            if measurement.fallback_reason is not None:
                raise RuntimeError("验收请求未取得本地计数")
            response = observer.invoke(
                call=lambda: bound.invoke(messages, config=config),
                messages=messages, thread_id=THREAD, role="primary", stage="append_baseline",
                epoch=state["epoch"], summary_ref=state["summary_ref"], model_name=MODEL,
                max_output=MAX_OUTPUT, tools=[history], extra=LIVE_OPTIONS,
                prefix_length=len(messages) - len(state["messages"]) + 2,
                budget=budget, estimated_input=measurement.tokens, input_count_method=measurement.method,
            )
            state["messages"].append(response)
            for call in response.tool_calls:
                if call["name"] != history.name:
                    raise ValueError("模型请求了未绑定的工具")
                state["messages"].append(history.invoke(call, config=config))


def run(directory=DEFAULT_DIRECTORY, *, live=False):
    events = EventStore(directory / "events.sqlite3", BlobStore(directory / "blobs"))
    budget = ApiBudget(events, THREAD, scope=SCOPE, scope_limit_cny="0.50", scope_max_calls=8)
    # 离线序列化仅用占位凭据。真实调用在 run_live 内另行创建。
    sdk = ChatDeepSeek(model=MODEL, api_key="offline-placeholder", max_retries=0)
    report = {"offline": replay_counts(events, sdk)}
    try:
        if live:
            if not report["offline"] or any(row["actual"] > row["count"] * 1.02 + 128 for row in report["offline"]):
                raise RuntimeError("离线样本未通过窗口保护校验")
            run_live(events, budget, directory)
    finally:
        report["live"] = live_metrics(events, sdk)
        report["scope_reserved_cny"], report["scope_attempts"] = map(str, budget.ledger(scope=SCOPE, reserved_only=True))
        report["scope_upper_cny"] = str(budget.ledger(scope=SCOPE)[0])
        report["total_upper_cny"], report["total_attempts"] = map(str, budget.ledger())
        (directory / REPORT_NAME).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    result = run(live=parser.parse_args().live)
    print(json.dumps({key: value for key, value in result.items() if key != "offline"}, ensure_ascii=False))
