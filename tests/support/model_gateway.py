"""Shared synthetic fixtures; no test collection or external initialization."""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from web_agent.storage.events import BlobStore, EventStore


def store(tmp_path):
    return EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))


def answer(inputs=100, outputs=10, cache=40, creation=20):
    return AIMessage(content="answer", usage_metadata={
        "input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs,
        "input_token_details": {"cache_read": cache, "cache_creation": creation},
    })


def invoke(observer, response=None, **kwargs):
    return observer.invoke(call=lambda: response or answer(), messages=[SystemMessage(content="fixed"), HumanMessage(content="task")],
        thread_id="t", role="primary", stage="test", epoch=0, model_name="deepseek-flash", max_output=100, **kwargs)
