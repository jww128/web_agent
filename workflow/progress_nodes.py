"""Instance-local workflow node factories with explicit dependencies."""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
import json
from web_agent.context.errors import ContextBudgetExceeded
from web_agent.domain.state import State
from web_agent.models.input_count import model_input_counter
from web_agent.observability.console import show_model_usage
from web_agent.observability.rollback_console import show_rollback_progress
from web_agent.runtime.facts import collect_committed_facts
from web_agent.runtime.node_persistence import fixed_next_node
from web_agent.runtime.rollback.runtime import settle_round
from web_agent.runtime.snapshots.review import (
    SNAPSHOT_REVIEW_EXTRA,
    SNAPSHOT_REVIEW_INSTRUCTION,
    record_snapshot_review,
)
from web_agent.shared.input_budget import count_for_window
from web_agent.workflow.nodes import verify_node
from web_agent.workflow.routes import loop_router, snapshot_checkpoint_next


def make_progress_nodes(
    *,
    events,
    fact_fields,
    max_rollbacks,
    observer,
    persistence,
    rag,
    services,
    settings,
    verify_node,
):
    def record_verify(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        update = verify_node(state)
        update["fact_scan_stats"] = {}
        if not fact_fields:
            update["fact_scan_status"] = "disabled"
        else:
            source = persistence.checkpoint_store.load_latest(thread_id=thread_id)
            if source is not None and source.next_node == "verify":
                update["facts"] = collect_committed_facts(
                    events, thread_id=thread_id, checkpoint_event_id=source.event_id,
                    after_sequence=source.state.get("fact_scan_sequence", 0), registered_fields=fact_fields,
                    diagnostics=update["fact_scan_stats"],
                )
                update["fact_scan_sequence"] = source.sequence
                update["fact_scan_status"] = "scanned"
            else:
                update["fact_scan_status"] = "unknown"
        committed = persistence.commit(
            thread_id=thread_id, node_name="verify", state_before=state, update=update,
            next_node_resolver=fixed_next_node("snapshot"), round_snapshot_pending=True,
        )
        show_rollback_progress("fact_scan", {"status": update["fact_scan_status"], **update["fact_scan_stats"]})
        return committed


    def snapshot_node(state: State, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        checkpoint = persistence.checkpoint_store.load_latest(thread_id=thread_id)
        if checkpoint is None or checkpoint.next_node != "snapshot":
            raise ValueError("snapshot node requires a committed round checkpoint")
        snapshot = persistence.checkpoint_store.ensure_round_snapshot(
            thread_id=thread_id, checkpoint_event_id=checkpoint.event_id,
        )
        if snapshot is None:
            raise ValueError("round checkpoint has no pending snapshot")
        snapshot_payload = events.load_content(snapshot)
        show_rollback_progress("snapshot_saved", {
            "round": snapshot_payload["round"], "snapshot_id": snapshot.event_id,
            "facts": len(snapshot_payload["fact_ids"]),
        })

        def evaluate(request):
            show_rollback_progress("snapshot_review_started", {})
            model = services.model.bind(max_tokens=settings.output_reserve, extra_body=SNAPSHOT_REVIEW_EXTRA)
            messages = [
                SystemMessage(content=SNAPSHOT_REVIEW_INSTRUCTION),
                HumanMessage(content=json.dumps(request, ensure_ascii=False)),
            ]
            measured = count_for_window(messages, extra=SNAPSHOT_REVIEW_EXTRA, counter=model_input_counter(model))
            if measured.guard_tokens > settings.input_budget:
                raise ContextBudgetExceeded("快照评估输入超出预算")
            response = observer.invoke(
                call=lambda: model.invoke(messages, config=config),
                messages=messages, thread_id=thread_id, role="primary", stage="snapshot_review",
                epoch=state.get("epoch", 0), model_name=getattr(services.model, "model_name", None),
                max_output=settings.output_reserve, extra=SNAPSHOT_REVIEW_EXTRA, prefix_length=1,
                estimated_input=measured.tokens, input_count_method=measured.method,
            )
            show_model_usage(response)
            return response

        if loop_router(state) != END:
            record_snapshot_review(events, snapshot, checkpoint.state.get("facts", {}), evaluate)
        reviewed = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"snapshot-review:{snapshot.event_id}")
        if reviewed is not None:
            show_rollback_progress("snapshot_review", {"record": events.load_content(reviewed)})
        else:
            reason = "终止轮" if loop_router(state) == END else "有效事实集合未变化"
            show_rollback_progress("snapshot_review_skipped", {"reason": reason})
        update = settle_round(events, state, checkpoint, snapshot,
                              can_continue=loop_router(state) != END, max_rollbacks=max_rollbacks)
        return persistence.commit(
            thread_id=thread_id, node_name="snapshot", state_before=state, update=update,
            next_node_resolver=lambda value: (
                "rag_prepare" if rag is not None and snapshot_checkpoint_next(value) is not None
                else snapshot_checkpoint_next(value)
            ),
        )

    return (record_verify, snapshot_node)
