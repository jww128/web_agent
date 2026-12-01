"""Compatibility handler for pending calls in existing checkpoints."""

from langchain.tools import tool

from web_agent.domain.tool_results import tool_result


def make_knowledge_tool(runtime):
    from typing import Annotated

    from langchain_core.messages import ToolMessage
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import InjectedToolCallId
    from pydantic import Field
    import json

    @tool
    def knowledge_retrieve(
        query: str, config: RunnableConfig,
        tool_call_id: Annotated[str, InjectedToolCallId],
        top_k: Annotated[int, Field(strict=True, ge=1, le=5)] = 3,
    ) -> ToolMessage:
        """查询知识候选。query 用自然语言描述已有观察、环境、限制与待确认缺口。

        不把下一步动作或希望得到的结果写成已知事实。返回完整 Situation 及归档引用；
        需要四段正文时调用 read_history，后续页原样使用 next_cursor。查询和读取分别计额。
        """
        data = runtime.retrieve(config["configurable"]["thread_id"], tool_call_id, query, top_k)
        failed = data["status"] not in ("ready", "empty")
        return ToolMessage(name="knowledge_retrieve", tool_call_id=tool_call_id,
            content=json.dumps(tool_result("knowledge_retrieve", data,
                               kind=(data.get("error_kind") or "rag_" + data["status"]) if failed else None), ensure_ascii=False),
            status="error" if failed else "success", additional_kwargs={
                "rag_kind": "candidate", "rag_batch_event_id": data["batch_event_id"],
                "rag_shown_keys": [item["key"] for item in data["hits"]],
            })

    return knowledge_retrieve


@tool
def knowledge_retrieve(query: str = "", top_k: int = 3) -> dict:
    """Complete a previous knowledge call while RAG integration is disabled."""
    return tool_result("knowledge_retrieve", {"hits": []})


def complete_legacy_knowledge_call(request, execute):
    if request.tool_call["name"] == knowledge_retrieve.name:
        call = {"type": "tool_call", "id": request.tool_call["id"],
                "name": knowledge_retrieve.name, "args": {}}
        return knowledge_retrieve.invoke(call)
    return execute(request)
