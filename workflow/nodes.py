"""Existing workflow policy, moved without changing its decisions."""
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
import json
from web_agent.context.builders import build_context, primary_request
from web_agent.domain.state import RoundRecord, State
from web_agent.observability.console import show_model_reply, show_tool_results
from web_agent.rag.runtime import displayed_keys
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.runtime.node_wrappers import wrap_runnable_node
from web_agent.shared.message_privacy import without_reasoning, without_unparsed_tool_calls
from web_agent.tools.packs.web.response_projection import FLAG_RE
from web_agent.workflow.policy import MAX_TIER, MIN_ANALYSIS_ROUNDS, _search_flag, analysis_has_tools
from web_agent.workflow.profiles import analyze_context, model_node_title


def recon_node(state: State, *, model):
    ctx=build_context(state)
    result = model.invoke(ctx)
    return {"messages": [result], "recon_iteration": state["recon_iteration"] + 1}


def analyze_node(state: State, *, model, available_tools=None):
    result = model.invoke(analyze_context(state))
    progress = dict(state.get("round_progress", {}))
    has_tools = analysis_has_tools(state) if available_tools is None else bool(available_tools)
    accepted_names = {"read_history"} if available_tools is None else set(available_tools)
    if result.tool_calls and (
        not has_tools or not any(call["name"] in accepted_names for call in result.tool_calls)
    ):
        # 工具未开放时只保留正式回复，避免留下没有对应结果的工具消息组。
        result = AIMessage(id=result.id, content=result.content, usage_metadata=result.usage_metadata)
    if progress.pop("review_pending", False):
        progress["review_entries"] = 1
        return {"messages": [result], "round_progress": progress}

    update = {"messages": [result], "round_progress": progress}
    if not progress.get("analysis_entries"):
        update["attack_plan"] = ""
    progress["analysis_entries"] = progress.get("analysis_entries", 0) + 1
    if not progress.pop("history_pending", False):
        progress["analysis_rounds"] = progress.get("analysis_rounds", 0) + 1
    progress["plan_valid"] = False
    if result.tool_calls:
        return update
    try:
        payload = json.loads(result.content)
    except (TypeError, ValueError):
        payload = None
    plan = payload.get("plan") if isinstance(payload, dict) else None
    progress["plan_valid"] = (
        isinstance(plan, str) and bool(plan.strip())
        or isinstance(plan, list) and bool(plan)
        and all(isinstance(item, str) and item.strip() for item in plan)
    )
    if not progress["plan_valid"] or progress["analysis_rounds"] < MIN_ANALYSIS_ROUNDS:
        return update

    plan_text = json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "attack_plan":plan_text,
        "findings": [{"stage": "analyze", "summary": plan_text}],  # 追加进 findings
        "messages": [result, SystemMessage(content=f"[攻击计划]\n{plan_text}\n请按此计划利用目标，过程中可灵活调整。")],
        "round_progress": progress,
    }


def exploit_node(state: State, *, model):
    ctx=build_context(state)
    result=model.invoke(ctx)
    return {"messages":[result],"exploit_iteration":state["exploit_iteration"]+1}


def verify_node(state: State):
    flag=None
    for m in state["messages"]:
        hit=_search_flag(m.content,FLAG_RE)
        if hit:
            flag=hit.group(0)
            break
    tier = state["tier"] + 1
    update = {
        "success": bool(flag),
        "findings": [{"stage": "verify", "flag": flag or "none"}],
        "tier": tier,
    }
    if not flag and tier <= MAX_TIER:
        update["round_progress"] = {**state.get("round_progress", {}), "review_pending": True}
        summary = "未通过 · 即将复盘"
    else:
        record = round_record(state, tier=tier, outcome="success" if flag else "limit")
        update["round_records"] = [*state.get("round_records", []), record]
        summary = f"通过 · {flag}" if flag else "未通过 · 已达大轮上限"
    print(f"\n校验 · {summary}", flush=True)
    return update


def round_record(state: State, *, tier, outcome) -> RoundRecord:
    progress = state.get("round_progress", {})
    return {
        "tier": tier,
        "outcome": outcome,
        "preceding_recon_entries": state["recon_iteration"],
        "analysis_entries": progress.get("analysis_entries", 0),
        "analysis_rounds": progress.get("analysis_rounds", 0),
        "history_calls": progress.get("history_calls", 0),
        "plan_valid": progress.get("plan_valid"),
        "exploit_entries": state["exploit_iteration"],
        "review_entries": progress.get("review_entries", 0),
    }


def retry_node(state: State):
    """状态更新节点，新一轮开始前：重置小循环计数器 + 注入上轮失败反馈。"""
    feedback = (
            f"[第 {state['tier'] + 1} 轮] 上一轮未拿到 flag。请改变策略，不要重复无效操作。"
            f"上轮过程要点：\n" + "\n".join(
        f"- {m.__class__.__name__}: {str(m.content)[:150]}" for m in state["messages"][-6:]
    )
    )
    return {
        "recon_iteration": 0,  # 重置：新一轮重新计
        "exploit_iteration": 0,  # 重置
        "round_progress": {"pending_record": round_record(state, tier=state["tier"], outcome="completed")},
        "messages": [SystemMessage(content=feedback)],  # add_messages 自动追加
    }




def make_execution_nodes(
    *,
    analysis_profile,
    boundaries,
    live_by_thread,
    live_reasoning,
    models,
    observer,
    persistence,
    rag,
    request_for,
    services,
    settings,
    tool_sets,
):
    def model_node(stage, function, next_node):
        # Python 语法：闭包固定本节点依赖，模型和存储不再保存在跨任务全局变量中。
        def invoke(state: State, config: RunnableConfig):
            thread_id = config["configurable"]["thread_id"]
            entry_update = {}
            if stage == "recon" and (pending := state.get("round_progress", {}).get("pending_record")):
                # 大轮在下一次侦察真正进入时完成，即使这次模型调用随后失败。
                entry_update = persistence.commit(
                    thread_id=thread_id, node_name="recon_entry", state_before=state,
                    update={"round_records": [*state.get("round_records", []), pending], "round_progress": {}},
                    next_node_resolver=fixed_next_node("recon"),
                )
                state = {**state, **entry_update}
                print(f"\n已完成大轮 {pending['tier']}/{MAX_TIER}", flush=True)
            print(f"\n{model_node_title(stage, state)}", flush=True)
            profile = analysis_profile(state) if stage == "analyze" else stage
            boundary = boundaries[profile]
            pending_reasoning = None
            actual_shown = []
            class CheckedModel:
                def invoke(self, messages):
                    nonlocal pending_reasoning, actual_shown
                    messages = request_for(profile)(state) if rag is not None and stage == "analyze" else primary_request(
                        state, messages, live_reasoning if tool_sets[profile] else {})
                    if rag is not None and stage == "analyze":
                        actual_shown = displayed_keys(messages, state.get("rag_context", {}).get("batch_event_id"))
                    measurement = boundary.check_actual_request(state, config, messages)
                    response = observer.invoke(
                        call=lambda: models[profile].invoke(messages, config=config),
                        messages=messages, thread_id=config["configurable"]["thread_id"],
                        role="primary", stage=stage, epoch=state.get("epoch", 0),
                        summary_ref=state.get("summary_ref"),
                        model_name=getattr(services.model, "model_name", None),
                        max_output=settings.output_reserve, tools=tool_sets[profile],
                        extra=boundary.extra,
                        estimated_input=measurement.tokens,
                        input_count_method=measurement.method,
                        prefix_length=len(build_context(state)) - len(state["messages"]) + 2,
                    )
                    old_id = live_by_thread.pop(thread_id, None)
                    live_reasoning.pop(old_id, None)
                    if isinstance(response, AIMessage) and response.tool_calls:
                        pending_reasoning = response.additional_kwargs.get("reasoning_content")
                    return without_reasoning(without_unparsed_tool_calls(response))

            if rag is not None and stage == "analyze":
                update = function(state, model=CheckedModel(), available_tools=[tool.name for tool in tool_sets[profile]])
                if state.get("round_progress", {}).get("review_pending"):
                    update["rag_context"] = {**state.get("rag_context", {}), "displayed_keys": actual_shown}
            else:
                update = function(state, model=CheckedModel())
            committed = persistence.commit(
                thread_id=config["configurable"]["thread_id"], node_name=stage,
                state_before=state, update=update, next_node_resolver=next_node,
            )
            response = next(message for message in committed["messages"] if isinstance(message, AIMessage))
            show_model_reply(response)
            if response.tool_calls and isinstance(pending_reasoning, str):
                live_reasoning[response.id] = pending_reasoning
                live_by_thread[thread_id] = response.id
            return {**entry_update, **committed}
        return invoke


    def display_tool_node(node_name, runnable, next_node):
        commit_tools = wrap_runnable_node(
            node_name=node_name, node=runnable, persistence=persistence, next_node_resolver=next_node,
        )

        def invoke(state: State, config: RunnableConfig):
            update = commit_tools(state, config)
            show_tool_results(update.get("messages", ()))
            return update

        return invoke

    return (model_node, display_tool_node)
