"""ToolNode adapter: quota gate, recorded-result reuse and framework errors.

The registry only assembles tools. This runtime adapter owns persistence-aware
dispatch and preserves existing result IDs, metadata and legacy recovery rules.
"""
import json
from langchain_core.messages import ToolMessage, messages_from_dict
from langgraph.prebuilt import ToolNode
from web_agent.storage.events import EventType
from web_agent.tools.contracts.errors import compact_invocation_error
from web_agent.observability.trace import tool_observation


def make_tool_node(tools, *, events, recorder, allowed_calls=None,
                   knowledge_enabled=False, fallback=None):
    def resume_result(request, execute):
        call = request.tool_call
        allowed = allowed_calls(request.state) if allowed_calls is not None else None
        if allowed is not None and (call["name"] not in ("read_history", "knowledge_retrieve")
                                    or call["id"] not in allowed):
            return ToolMessage(
                content="该工具未开放或历史回查配额已用完。",
                name=call["name"], tool_call_id=call["id"], status="error",
            )
        thread_id = request.runtime.config["configurable"]["thread_id"]
        event = events.get_by_dedupe_key(thread_id=thread_id, dedupe_key=f"tool-result:{call['id']}")
        if event is not None:
            if event.event_type != EventType.TOOL_RESULT or event.metadata["tool_name"] != call["name"]:
                raise ValueError("已记录的工具结果与待处理调用不一致")
            following = events.iter_events(thread_id, start_sequence=event.sequence + 1,
                                           end_sequence=event.sequence + 1)
            snapshot = next(following, None)
            if (snapshot is not None and snapshot.event_type == EventType.MESSAGE_SNAPSHOT
                    and snapshot.metadata.get("message_id") == event.metadata["message_id"]):
                saved = messages_from_dict([events.load_content(snapshot)])[0]
                if isinstance(saved, ToolMessage) and saved.tool_call_id == call["id"]:
                    prepared = recorder.prepare_message(thread_id=thread_id, message=saved)
                    with tool_observation(call, reused=True):
                        pass
                    return prepared
            content = events.load_content(event)
            metadata = {}
            if call["name"] == "read_history" and isinstance(content, dict) and "history_reference" in content:
                metadata, content = content, ""
            if knowledge_enabled and call["name"] == "knowledge_retrieve":
                try:
                    data = json.loads(content)["data"] if isinstance(content, str) else content["data"]
                    metadata.update(rag_kind="candidate", rag_batch_event_id=data["batch_event_id"],
                                    rag_shown_keys=[item["key"] for item in data["hits"]])
                except (KeyError, ValueError, TypeError):
                    pass
            restored = ToolMessage(
                id=event.metadata["message_id"], name=call["name"], tool_call_id=call["id"],
                content=content, additional_kwargs=metadata,
                status=event.metadata.get("message_status") or (
                    "error" if event.metadata.get("status") == "error" else "success"
                ),
            )
            with tool_observation(call, reused=True):
                pass
            return restored
        def observed_execute(request):
            with tool_observation(request.tool_call):
                return execute(request)
        if fallback is not None:
            return fallback(request, observed_execute)
        return observed_execute(request)
    return ToolNode(tools, handle_tool_errors=compact_invocation_error, wrap_tool_call=resume_result)
