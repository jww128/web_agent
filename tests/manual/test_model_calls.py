"""Legacy evaluation-dependent reporting checks; excluded from offline collection."""
from decimal import Decimal
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.observability.events import EventRecorder
from web_agent.models.budget import ApiBudget
from web_agent.models.budget import ApiBudgetExceeded
from web_agent.models.gateway import ModelGateway
from web_agent.observability.model_calls import call_records
from web_agent.observability.model_calls import normalize_usage
from web_agent.tests.eval_context_live import aggregate, grade_readback
from web_agent.tests.support.model_gateway import store
from web_agent.tests.support.model_gateway import answer
from web_agent.tests.support.model_gateway import invoke

def test_actual_cache_pricing_and_weighted_aggregation(tmp_path):
    events = store(tmp_path)
    budget = ApiBudget(events, "t")
    observer = ModelGateway(events)
    invoke(observer, answer(100, 10, 90), budget=budget)
    invoke(observer, answer(300, 10, 30), budget=budget)
    invoke(observer, AIMessage(content="unknown"), budget=budget)
    report = aggregate(call_records(events, "t"))["primary:test"]
    assert report["cache_hit_rate_known_calls"] == .3
    assert report["known_cache_calls"] == 2 and report["calls"] == 3
    assert budget.ledger()[0] > 0


def test_readback_marker_in_explanation_is_not_an_answer_pass():
    grade = grade_readback('{"说明":"原文提到 calibration-48217", "原始测量备注":"未记录"}')
    assert grade["text_contains_marker"] is True and grade["reports_missing"] is True
    assert grade["verbatim_correct"] is None
    assert grade_readback('{"verbatim":"calibration-48217"}')["verbatim_correct"] is True
