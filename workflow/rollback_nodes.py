"""Instance-local workflow node factories with explicit dependencies."""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
import json
from web_agent.context.compression import SUMMARY_EXTRA
from web_agent.context.errors import ContextBudgetExceeded
from web_agent.context.summary_batches import SummaryBatchError
from web_agent.domain.state import State
from web_agent.observability.console import show_model_usage
from web_agent.observability.rollback_console import show_rollback_progress
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.runtime.rollback.batches import BranchSummaryBatcher
from web_agent.runtime.rollback.runtime import (
    prepare_rollback,
    replacement_update,
    summary_input,
    summary_instruction,
)
from web_agent.shared.input_budget import count_for_window
from web_agent.workflow.nodes import round_record


def make_rollback_node(
    *,
    analysis_profile,
    events,
    observer,
    persistence,
    rag,
    request_for,
    services,
    settings,
    stage_options,
    tool_sets,
):
    def rollback_prepare(state: State, config: RunnableConfig):
        from langchain_core.messages import convert_to_openai_messages
        from langchain_core.utils.function_calling import convert_to_openai_tool
        thread_id = config["configurable"]["thread_id"]

        def invoke_secondary(messages, stage):
            measured = count_for_window(messages, extra=SUMMARY_EXTRA)
            if measured.guard_tokens > settings.summary_input_limit:
                if stage == "branch_summary":
                    raise SummaryBatchError("summary_input_too_large")
                raise ContextBudgetExceeded("分支整理输入超出预算")
            model = services.summarizer
            if callable(getattr(model, "bind", None)):
                model = model.bind(max_tokens=settings.summary_output_limit, extra_body=SUMMARY_EXTRA)
            response = observer.invoke(
                call=lambda: model.invoke(messages), messages=messages, thread_id=thread_id,
                role="secondary", stage=stage, epoch=state.get("epoch", 0),
                max_output=settings.summary_output_limit, extra=SUMMARY_EXTRA,
                estimated_input=measured.tokens, input_count_method=measured.method,
            )
            show_model_usage(response)
            return response

        def evaluate(descriptor):
            supplied = getattr(services, "branch_summary_evaluator", None)
            if supplied is not None:
                return supplied(descriptor)
            payload = summary_input(events, thread_id, descriptor)
            return invoke_secondary([SystemMessage(content=summary_instruction()),
                                     HumanMessage(content=json.dumps(payload, ensure_ascii=False))], "branch_summary")

        def compress(handoff, mode):
            supplied = getattr(services, "handoff_compressor", None)
            if supplied is not None:
                return supplied(handoff, mode)
            instruction = (
                "Shorten each handoff text while retaining all fact_ids and event_ids in its section. "
                "Return the same JSON sections overview, attempts and open_questions. "
                "Preserve every nonempty section. Compression mode: " + mode
            )
            return invoke_secondary([SystemMessage(content=instruction),
                                     HumanMessage(content=json.dumps(handoff, ensure_ascii=False))], "handoff_" + mode)

        def request_builder(messages):
            prepared = {**state, "messages": messages, "summary": "", "summary_ref": None, "round_progress": {}}
            if rag is not None:
                prepared.update(rag_context={}, rag_control={"quota": state.get("rag_control", {}).get("quota", {})})
            profile = analysis_profile(prepared)
            outgoing = request_for(profile)(prepared)
            schemas = [convert_to_openai_tool(tool) for tool in tool_sets[profile]]
            serialize = getattr(services.model, "_get_request_payload", None)
            if callable(serialize):
                return serialize(outgoing, tools=schemas, max_tokens=settings.output_reserve,
                                 extra_body=stage_options[profile])
            return {"messages": convert_to_openai_messages(outgoing), "tools": schemas,
                    "max_tokens": settings.output_reserve, "extra_body": stage_options[profile]}

        def branch_request(payload):
            return [SystemMessage(content=summary_instruction() +
                " Merge existing_summary with these records into the same complete JSON structure. "
                "text_span identifies complete ordered fragments of the same source event; "
                "message_group identifies related messages. Preserve earlier citations and environment history."),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, sort_keys=True))]

        summary_batcher = BranchSummaryBatcher(
            payload=lambda scope: summary_input(events, thread_id, scope), make_request=branch_request,
            measure=lambda messages: count_for_window(messages, extra=SUMMARY_EXTRA),
            invoke=lambda messages: invoke_secondary(messages, "branch_summary"),
            input_limit=settings.summary_input_limit, output_limit=settings.summary_output_limit,
            model_name=getattr(services.summarizer, "model_name", type(services.summarizer).__name__),
        ) if getattr(services, "branch_summary_evaluator", None) is None else None
        prepared = prepare_rollback(events, state, thread_id=thread_id, input_budget=settings.input_budget,
                                    evaluate=evaluate, request_builder=request_builder, compress=compress,
                                    summary_batcher=summary_batcher)
        if prepared.ok:
            update = replacement_update(state, prepared)
            update["round_records"] = [*state.get("round_records", []), round_record(state, tier=state["tier"], outcome="completed")]
            source = events.get_event(state["branch_control"]["preparation"]["checkpoint_event_id"])
            update["branch_control"]["start_sequence"] = source.sequence + 1
            next_node = "context_analyze"
        else:
            control = {**state["branch_control"], "preparation": None, "last_outcome": prepared.reason}
            update = {"branch_control": control}
            next_node = "retry"
        if prepared.ok:
            show_rollback_progress("commit_started", {})
        try:
            committed = persistence.commit(thread_id=thread_id, node_name="rollback_prepare", state_before=state,
                                           update=update, next_node_resolver=fixed_next_node(next_node))
        except Exception as exc:
            show_rollback_progress("commit_failed", {"error_type": type(exc).__name__})
            raise
        if prepared.ok:
            show_rollback_progress("committed", {
                "old_branch": state["branch_control"]["branch_id"],
                "new_branch": update["branch_control"]["branch_id"],
                "count": update["branch_control"]["rollback_count"],
            })
        else:
            show_rollback_progress("cancelled", {"reason": prepared.reason})
        return committed

    return rollback_prepare
