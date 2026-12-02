"""Deterministic synthetic model-call input shared by baseline and migration checks."""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from web_agent.models.budget import ApiBudget
from web_agent.storage.events import BlobStore, EventStore


def recorded_fixture(gateway_type, directory):
    events = EventStore(directory / "events.sqlite3", BlobStore(directory / "blobs"))

    @tool
    def fixture_count(value: int) -> dict:
        """Return a synthetic count."""
        return {"count": value}

    messages = [SystemMessage(id="fixture-system", content="SYNTHETIC_SYSTEM"),
                HumanMessage(id="fixture-user", content="SYNTHETIC_INPUT"),
                AIMessage(id="fixture-prior", content="SYNTHETIC_PRIOR", additional_kwargs={
                    "reasoning_content": "SYNTHETIC_PRIVATE_REQUEST"})]
    response = AIMessage(id="fixture-response", content="SYNTHETIC_RESPONSE", additional_kwargs={
        "reasoning_content": "SYNTHETIC_PRIVATE_RESPONSE"},
        usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25,
                        "input_token_details": {"cache_read": 5}},
        response_metadata={"finish_reason": "stop", "model_name": "fixture-model"})
    returned = gateway_type(events).invoke(call=lambda: response, messages=messages,
        thread_id="fixture-thread", role="primary", stage="fixture", epoch=2,
        model_name="deepseek-flash", max_output=64, tools=[fixture_count],
        extra={"synthetic_option": True}, estimated_input=7, input_count_method="provided",
        budget=ApiBudget(events, "fixture-thread"))
    assert returned is response
    assert response.additional_kwargs["reasoning_content"] == "SYNTHETIC_PRIVATE_RESPONSE"
    rows, blobs = [], {}
    for event in events.iter_events("fixture-thread"):
        payload = events.load_content(event)
        assert payload["call_id"]
        payload["call_id"] = "CALL_ID"
        if "started_event_id" in payload:
            assert payload["started_event_id"]
            payload["started_event_id"] = "STARTED_EVENT_ID"
        if "elapsed_ms" in payload:
            assert payload["elapsed_ms"] >= 0
            payload["elapsed_ms"] = 0
        for name in ("request_ref", "response_ref"):
            if payload.get(name):
                text = events.blob_store.get_text(payload[name])
                blobs[payload[name]] = text
                if name == "request_ref":
                    for ref in json.loads(text)["message_refs"]:
                        blobs[ref] = events.blob_store.get_text(ref)
        rows.append({"event_type": event.event_type.value, "payload": payload})
    result = {"records": rows, "blobs": blobs}
    assert "SYNTHETIC_PRIVATE" not in json.dumps(result)
    return result
