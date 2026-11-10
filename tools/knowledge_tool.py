"""Compatibility handler for pending calls in existing checkpoints."""

from langchain.tools import tool

from web_agent.tools.result import tool_result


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
