"""One lifecycle for primary, summary and review model calls.

Input preflight remains with its owning context module. The gateway publishes
started before dispatch, retains unknown results, records exceptions, and only
settles a budget after a persisted successful result. Callers supply the actual
bound-model invocation so its configuration and request representation agree.
"""
from __future__ import annotations
from langchain_core.messages import BaseMessage
import time
from web_agent.models.budget import ApiBudget
from web_agent.observability.model_calls import ModelCallRecorder
from web_agent.observability.trace import link_model
from web_agent.observability.http_capture import capture_scope


class ModelGateway:
    def __init__(self, events=None, *, recorder=None):
        if recorder is None and events is None:
            raise ValueError("an event store or model-call recorder is required")
        self.recorder = recorder if recorder is not None else ModelCallRecorder(events)

    def invoke(self, *, call, messages, thread_id, role, stage, epoch,
               summary_ref=None, model_name=None, max_output=None, tools=(), extra=None,
               prefix_length=2, budget: ApiBudget | None = None, estimated_input=None,
               input_count_method=None):
        record = self.recorder.start(
            messages=messages,
            thread_id=thread_id,
            role=role,
            stage=stage,
            epoch=epoch,
            summary_ref=summary_ref,
            model_name=model_name,
            max_output=max_output,
            tools=tools,
            extra=extra,
            prefix_length=prefix_length,
            budget=budget,
            estimated_input=estimated_input,
            input_count_method=input_count_method,
        )
        link_model(record, messages, role=role, stage=stage)
        clock = time.perf_counter()
        try:
            with capture_scope(getattr(self.recorder, "events", None), thread_id, getattr(record, "call_id", None)):
                response = call()
        except BaseException as exc:
            self.recorder.failed(record, exc, elapsed_ms=(time.perf_counter() - clock) * 1000)
            raise
        elapsed = (time.perf_counter() - clock) * 1000
        if not isinstance(response, BaseMessage):
            raise TypeError("model response must be BaseMessage")
        self.recorder.succeeded(record, response, elapsed_ms=elapsed, budget=budget)
        if budget is not None:
            budget.check_settled()
        return response
