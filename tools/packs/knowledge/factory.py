"""Bind history and knowledge to the event store and optional RAG runtime."""


def create_tools(services):
    from web_agent.tools.packs.knowledge.history import make_history_tool
    from web_agent.tools.packs.knowledge.tools import make_knowledge_tool, knowledge_retrieve

    if services.events is None:
        raise ValueError("knowledge pack requires an event store")
    return (
        make_history_tool(services.events),
        make_knowledge_tool(services.rag) if services.rag is not None else knowledge_retrieve.model_copy(deep=True),
    )
