"""History recall tool factory; event storage is supplied by the caller."""
from typing import Annotated
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from web_agent.domain.history import _HistoryReference
from web_agent.storage.history.codec import _HistoryMessageCodec
from web_agent.runtime.node_wrappers import _get_thread_id


def make_history_tool(events):
    codec = _HistoryMessageCodec(events)

    @tool
    def read_history(
        archive_event_id: str, message_id: str,
        config: RunnableConfig,
        tool_call_id: Annotated[str, InjectedToolCallId],
        cursor: Annotated[str | None, "翻页时原样传入上一页返回的 next_cursor"] = None,
    ) -> ToolMessage:
        """按程序提供的引用读取历史消息或摘要。

        原样传入「历史摘要引用」或回查视图里的 archive_event_id 和 message_id。
        模型正式回复和工具结果依序分页。直接给出工具结果引用可跳读。
        如果返回 next_cursor，保持原来的两个引用参数并传入该游标。
        """
        # Python 语法：Annotated 隐藏注入参数，模型只填写两个引用字段。
        ref = _HistoryReference(archive_event_id=archive_event_id, message_id=message_id)
        return codec.prepare_page(thread_id=_get_thread_id(config), reference=ref,
                                  cursor=cursor, tool_call_id=tool_call_id)

    return read_history
