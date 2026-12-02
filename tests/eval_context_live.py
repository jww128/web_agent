"""开发期显式验收入口；普通 pytest 不运行，也不在产品终端增加命令。

在 agent 目录：python -m web_agent.tests.eval_context_live
数据、预算台账可跨进程保留；重复执行继续占用同一份 9 元阈值。
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from web_agent.context.compression import _ContextCompressor
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.context.builders import build_context
from web_agent.shared.input_budget import estimate_input
from web_agent.tools.packs.knowledge.history import make_history_tool
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.observability.events import EventRecorder
from web_agent.storage.events import BlobStore, EventStore
from web_agent.runtime.execution import compile_from_entry
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.models.budget import ApiBudget
from web_agent.models.gateway import ModelGateway
from web_agent.observability.model_calls import call_records
from web_agent.runtime.node_persistence import NodePersistence, fixed_next_node
from web_agent.runtime.node_wrappers import wrap_runnable_node
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.domain.state import State, make_initial_state
from web_agent.runtime.state_projector import StateProjector


THREAD = "4e1-live-20261106"
MODEL = "deepseek-flash"
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / ".runtime_eval" / "4E-1-20261106"


def fixtures(run_id):
    fixed = "\n".join(
        f"资料规则 {i:03d}：记录库存变更的时间、标识、结果和未解决事项；不同箱号不能合并，旧值与修订值须区分；没有记录的细节不能猜测。"
        for i in range(48)
    )
    messages = [
        SystemMessage(id=f"{run_id}:system", content=f"你是本地仓储资料助手。验收编号 {run_id}。\n" + fixed),
        HumanMessage(id=f"{run_id}:task", content="整理仓储资料，保留标识、期限及待处理事项。需要核实细节时可按引用回查。"),
        AIMessage(id=f"{run_id}:critical", content="蓝箱编号 MN-7346；交付期限 2026-12-08；待处理事项 seal-check。原始测量备注 calibration-48217，需要时以原文为准。"),
    ]
    messages += [AIMessage(id=f"{run_id}:old-{i}", content=f"库存观察 {i:02d}：普通箱 Q-{i:03d} 已清点，计数 {i + 21}，暂无新变更。") for i in range(16)]
    messages += [AIMessage(id=f"{run_id}:recent-{i}", content=f"近期记录 {i}：继续整理普通箱标签，未改变蓝箱信息。") for i in range(12)]
    return make_initial_state(target="local-fixture", goal="整理本地仓储记录", messages=messages)


def aggregate(rows):
    groups = {}
    for row in rows:
        key = row["role"] + ":" + row["stage"]
        group = groups.setdefault(key, {"calls": 0, "succeeded": 0, "known_cache_calls": 0,
                                        "input_known_sum": 0, "output_known_sum": 0,
                                        "cache_paired_input": 0, "cache_read_sum": 0,
                                        "cache_creation_known_sum": 0, "cache_creation_known_calls": 0,
                                        "elapsed_ms": 0})
        group["calls"] += 1
        result = row["result"]
        if not result:
            continue
        group["elapsed_ms"] += result["elapsed_ms"]
        if result["status"] != "succeeded":
            continue
        group["succeeded"] += 1
        usage = result["usage"]
        for name in ("input", "output"):
            if usage[f"{name}_tokens"] is not None:
                group[f"{name}_known_sum"] += usage[f"{name}_tokens"]
        if usage["cache_read"] is not None and usage["input_tokens"]:
            group["known_cache_calls"] += 1
            group["cache_paired_input"] += usage["input_tokens"]
            group["cache_read_sum"] += usage["cache_read"]
        if usage["cache_creation"] is not None:
            group["cache_creation_known_sum"] += usage["cache_creation"]
            group["cache_creation_known_calls"] += 1
    for group in groups.values():
        group["cache_hit_rate_known_calls"] = (
            group["cache_read_sum"] / group["cache_paired_input"] if group["cache_paired_input"] else None
        )
    return groups


def grade_readback(text, expected="calibration-48217"):
    """字符串出现仅说明提到了标识，不能据此判定回答正确。"""
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    return {
        "text_contains_marker": expected in text,
        "reports_missing": any(word in text for word in ("未找到", "未记录", "不存在")),
        "verbatim_correct": parsed.get("verbatim") == expected if "verbatim" in parsed else None,
    }


def run(directory=DEFAULT_DIRECTORY, *, resume=False):
    # 只有显式运行本函数才加载凭据、创建客户端或联网。
    from dotenv import dotenv_values
    from langchain_deepseek import ChatDeepSeek

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    events = EventStore(directory / "events.sqlite3", BlobStore(directory / "blobs"))
    budget = ApiBudget(events, THREAD, limit_cny="9", max_calls=30)
    observer = ModelGateway(events)
    key = dotenv_values(Path(__file__).resolve().parents[2] / ".env").get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("缺少 DEEPSEEK_API_KEY")
    model = ChatDeepSeek(model=MODEL, api_key=key, base_url="https://api.deepseek.com",
                         max_tokens=2048, max_retries=0, timeout=45,
                         extra_body={"thinking": {"type": "disabled"}})
    recorder = EventRecorder(events)
    snapshots = ContextSnapshotStore(events.blob_store)
    checkpoints = CheckpointStore(events)
    persistence = NodePersistence(NodeOutputRecorder(recorder), StateProjector(), checkpoints, snapshots)
    loader = RecoveryLoader(checkpoints, MessageRebuilder(events), snapshots)
    history = make_history_tool(events)
    run_id = uuid.uuid4().hex[:12]
    state = fixtures(run_id)
    checks = {"run_id": run_id, "model": MODEL, "budget_limit_cny": "9",
              "rounds": [], "errors": [], "guided_recall": None}
    if resume:
        prior = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if len(prior.get("rounds", [])) != 3:
            raise ValueError("仅支持从已完成三轮压缩的验收恢复")
        (directory / f"report-{prior['run_id']}-before-resume-{budget.ledger()[1]}.json").write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8")
        checks = prior
        run_id = prior["run_id"]
        checks["previous_errors"] = checks.get("previous_errors", []) + checks["errors"]
        checks["errors"] = []
        checks["resumed"] = True
        state = loader.load_latest(thread_id=THREAD).to_state()
    config = {"configurable": {"thread_id": THREAD}}

    def balance():
        import httpx
        try:
            response = httpx.get("https://api.deepseek.com/user/balance", headers={"Authorization": "Bearer " + key}, timeout=15)
            if response.status_code == 200:
                rows = response.json().get("balance_infos", [])
                return next((r.get("total_balance") for r in rows if r.get("currency") == "CNY"), None)
        except Exception:
            pass
        return None

    if not resume:
        checks["balance_before_cny"] = balance()

    def invoke(messages, stage, current, *, tools=(), thinking=False, json_mode=False):
        extra = {"thinking": {"type": "enabled" if thinking else "disabled"}}
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
        bound = model.bind_tools(list(tools)) if tools else model
        body = {"thinking": extra["thinking"]}
        if json_mode or tools:
            body["response_format"] = {"type": "json_object"}
        return observer.invoke(
            call=lambda: bound.invoke(messages, config=config, extra_body=body),
            messages=messages, thread_id=THREAD, role="primary", stage=stage,
            epoch=current.get("epoch", 0), summary_ref=current.get("summary_ref"),
            model_name=MODEL, max_output=2048, tools=tools, extra=extra,
            prefix_length=len(build_context(current)) - len(current["messages"]) + 2,
            budget=budget,
        )

    def save_update(current, update, name, next_node="eval_next"):
        normalized = persistence.commit(thread_id=THREAD, node_name=name, state_before=current,
                                        update=update, next_node_resolver=fixed_next_node(next_node))
        return {**current, **normalized, "messages": add_messages(current["messages"], normalized.get("messages", []))}

    def execute_history(current, name):
        builder = StateGraph(State)
        builder.add_node("history", wrap_runnable_node(node_name=name,
            node=ToolNode([history]), persistence=persistence, next_node_resolver=fixed_next_node("eval_answer")))
        builder.add_edge("history", END)
        compile_from_entry(builder, entry_node="history").invoke(current, config=config)
        return loader.load_latest(thread_id=THREAD).to_state()

    try:
        # 相同固定前缀重复调用；首次只代表本次首次，不能认定为服务端绝对冷缓存。
        repeated = [*build_context(state), HumanMessage(content='只输出 JSON：{"ready":true}。')]
        for _ in range(0 if resume else 3):
            response = invoke(repeated, "stable_prefix", state, json_mode=True)
            json.loads(response.content)
        if not resume:
            baseline = invoke([*build_context(state), HumanMessage(content="按现有记录输出蓝箱编号、交付期限、待处理事项，返回 JSON。")], "baseline_answer", state, json_mode=True)
            checks["baseline_answer"] = baseline.content
        compressor = _ContextCompressor(events, model, recorder=observer, budget=budget)
        for index in range(0 if resume else 3):
            before = state
            result = compressor.prepare(thread_id=THREAD, state=state)
            if result.status != "ready":
                raise RuntimeError("compression_" + str(result.reason))
            state = save_update(state, result.as_update(state), f"eval_compress_{run_id}_{index}")
            restored = loader.load_latest(thread_id=THREAD).to_state()
            if restored != state:
                raise AssertionError("restored window differs")
            state = restored
            answer = invoke([*build_context(state), HumanMessage(content="按当前有效记录输出蓝箱编号、交付期限、待处理事项，返回 JSON。")], "compressed_answer", state, json_mode=True)
            expected_date = "2026-12-08" if index == 0 else "2026-12-11"
            checks["rounds"].append({
                "epoch": state["epoch"], "summary_ref": state["summary_ref"],
                "summary": json.loads(state["summary"]), "answer": answer.content,
                "answer_keeps_expected": all(text in answer.content for text in ("MN-7346", expected_date, "seal-check")),
                "summary_keeps_expected": all(text in state["summary"] for text in ("MN-7346", expected_date, "seal-check")),
                "before_messages": len(before["messages"]), "after_messages": len(state["messages"]),
                "before_estimated_input": estimate_input(build_context(before)),
                "after_estimated_input": estimate_input(build_context(state)),
                "restored_equal": True,
            })
            if index < 2:
                additions = [AIMessage(id=f"{run_id}:revision-{index}", content="蓝箱交付期限正式修订为 2026-12-11；原期限不再生效。MN-7346 的 seal-check 仍未完成。")]
                additions += [AIMessage(id=f"{run_id}:batch-{index}-{i}", content=f"新增普通箱记录 {index}-{i}：清点完成，无关键信息变化。") for i in range(13)]
                state = save_update(state, {"messages": additions}, f"eval_append_{run_id}_{index}")
        # 强制需要原文的引导式回查：测试工具协议与恢复，不冒充自发回查能力。
        query = HumanMessage(id=f"{run_id}:question", content=(
            "请找出最初蓝箱记录中的原始测量备注，不能用编号或期限代替。必须先调用 read_history 读取当前摘要引用，"
            "按 next_cursor 翻页，找到来源引用后按引用读取原文，最后只输出 JSON。"
        ))
        if not any(m.id == query.id for m in state["messages"]):
            state = save_update(state, {"messages": [query]}, f"eval_query_{run_id}")
        round_tag = budget.ledger()[1]
        previous = checks.get("guided_recall") or {}
        calls = previous.get("tool_calls", 0) if resume else 0
        if resume and getattr(state["messages"][-1], "tool_calls", None):
            checks.setdefault("previous_recall_results", []).append(previous)
            pending = len(state["messages"][-1].tool_calls)
            state = execute_history(state, f"eval_resume_history_{run_id}_{round_tag}")
            calls += pending
            state = save_update(state, {"messages": [HumanMessage(
                id=f"{run_id}:continue-{round_tag}", content="补充：允许继续沿引用核验最初原文；已有工具结果可以直接使用，找到测量备注后给出 JSON。",
            )]}, f"eval_continue_{run_id}_{round_tag}")
        for step in range(0 if previous.get("contains_expected") else 6):
            stage = "guided_recall_extension" if calls >= 2 else "guided_recall"
            response = invoke(build_context(state), stage, state, tools=[history], json_mode=True)
            state = save_update(state, {"messages": [response]}, f"eval_recall_response_{run_id}_{round_tag}_{step}")
            if not response.tool_calls:
                checks["guided_recall"] = {"tool_calls": calls, "answer": response.content,
                                            "contains_expected": "calibration-48217" in response.content}
                break
            if step == 5:
                checks["guided_recall"] = {"tool_calls": calls, "stopped": "tool_round_limit"}
                break
            state = execute_history(state, f"eval_history_{run_id}_{round_tag}_{step}")
            # 重新创建预算器和加载恢复点，验证预算及引用不依赖进程内累计值。
            budget = ApiBudget(events, THREAD, limit_cny="9", max_calls=30)
            state = loader.load_latest(thread_id=THREAD).to_state()
            calls += len(response.tool_calls)
        # 小输入验证默认思考模式与 JSON/工具声明共存；不把非思考模式当成默认生产模式。
        if not checks.get("thinking_probe"):
            probe = invoke([SystemMessage(content="你是本地资料助手。"), HumanMessage(content='不要调用工具，只输出 JSON：{"ok":true}。')],
                           "thinking_json_tools", state, tools=[history], thinking=True, json_mode=True)
            checks["thinking_probe"] = {"content": probe.content, "finish_reason": probe.response_metadata.get("finish_reason"),
                                        "has_reasoning": bool(probe.additional_kwargs.get("reasoning_content"))}
        if checks.get("guided_recall", {}).get("answer"):
            checks["guided_recall"]["assessment"] = grade_readback(checks["guided_recall"]["answer"])
            observed = False
            for message in state["messages"]:
                if message.type == "tool" and message.additional_kwargs.get("history_reference"):
                    payload = json.loads(message.content)
                    data = payload.get("data", {})
                    observed |= (data.get("reference", {}).get("message_id") == f"{run_id}:critical"
                                 and bool(data.get("text")))
                    observed |= any(
                        item["原文"]["data"].get("id") == f"{run_id}:critical"
                        for item in payload.get("关联资料", [])
                    )
            checks["guided_recall"]["original_body_observed"] = observed
            if not checks.get("verbatim_control"):
                prompt = HumanMessage(content='只从已返回的最初原文逐字摘录：“原始测量备注”之后、逗号之前的字符串。不要解释字段含义，不再调用工具。只返回 JSON，字段名为 verbatim。')
                control = invoke([*build_context(state), prompt], "verbatim_readback_control", state, json_mode=True)
                checks["verbatim_control"] = {"answer": control.content, **grade_readback(control.content)}
        if not (checks.get("thinking_tool_roundtrip") or {}).get("passed"):
            if checks.get("thinking_tool_roundtrip"):
                checks.setdefault("previous_thinking_tool_roundtrips", []).append(checks["thinking_tool_roundtrip"])
            ref = checks["rounds"][0]["summary_ref"]
            probe_messages = [SystemMessage(content="你是本地资料助手，只调用一次工具，读完后给出 JSON 回答。"),
                HumanMessage(content="先调用 read_history 读取这条引用，再回答蓝箱编号。引用：" + json.dumps(ref))]
            probe_state = make_initial_state(target="local", goal="工具回传兼容", messages=probe_messages)
            try:
                request = invoke(probe_messages, "thinking_tool_request", probe_state, tools=[history], thinking=True, json_mode=True)
                if not request.tool_calls:
                    raise AssertionError("thinking probe did not call tool")
                results = [history.invoke(call, config=config) for call in request.tool_calls]
                reply = invoke([*probe_messages, request, *results], "thinking_tool_answer", probe_state,
                               tools=[history], thinking=True, json_mode=True)
                checks["thinking_tool_roundtrip"] = {
                    "passed": not reply.tool_calls and "MN-7346" in reply.content,
                    "request_has_reasoning": bool(request.additional_kwargs.get("reasoning_content")),
                    "answer": reply.content,
                }
            except Exception as exc:
                body = getattr(exc, "body", None)
                message = body.get("message", "") if isinstance(body, dict) else ""
                checks["thinking_tool_roundtrip"] = {"passed": False, "error_type": type(exc).__name__,
                    "reasoning_protocol_error": "reasoning_content" in message}
    except Exception as exc:
        import traceback
        checks["errors"].append({"type": type(exc).__name__,
            "reason": str(exc) if isinstance(exc, (AssertionError, RuntimeError)) and type(exc).__module__ == "builtins" else "see persisted call status",
            "frames": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name} for f in traceback.extract_tb(exc.__traceback__)]})
    finally:
        rows = call_records(events, THREAD)
        checks["calls"] = rows
        checks["groups"] = aggregate(rows)
        checks["budget_upper_used_cny"], checks["budget_calls"] = map(str, budget.ledger())
        checks["pricing_source"] = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"
        checks["balance_after_cny"] = balance()
        (directory / "report.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
        (directory / f"report-{run_id}.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    return checks


if __name__ == "__main__":
    result = run()
    print(json.dumps({"directory": str(DEFAULT_DIRECTORY), "errors": result["errors"],
                      "budget_upper_used_cny": result["budget_upper_used_cny"], "calls": result["budget_calls"]}, ensure_ascii=False))
