from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek


def _validate_tool_pairs(messages: list[dict]) -> None:
    """Require one tool result for every serialized call ID within its group."""
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("工具调用与结果未完整配对：存在重复或无对应调用的结果")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("工具调用与结果未完整配对：调用组缺少结果")
        calls = message.get("tool_calls") if message["role"] == "assistant" else None
        if calls:
            ids = [call.get("id") for call in calls]
            if any(not isinstance(call_id, str) or not call_id for call_id in ids) or len(set(ids)) != len(ids):
                raise ValueError("工具调用与结果未完整配对：调用标识为空或重复")
            pending.update(ids)
    if pending:
        raise ValueError("工具调用与结果未完整配对：调用组缺少结果")


class DeepSeekToolChat(ChatDeepSeek):
    """Web Agent 主模型的 DeepSeek 请求适配。"""

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs,
    ) -> dict:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        _validate_tool_pairs(payload["messages"])
        extra = payload.get("extra_body") or {}
        tools = extra.get("tools", payload.get("tools"))
        thinking = extra.get("thinking", payload.get("thinking")) or {}
        if not tools or thinking.get("type") == "disabled":
            return payload

        # Python 语法：strict=True 要求两个序列等长，避免给错误的消息挂上推理原文。
        for source, outgoing in zip(messages, payload["messages"], strict=True):
            if isinstance(source, AIMessage):
                reasoning = source.additional_kwargs.get("reasoning_content")
                # 保留模型返回的空字符串。旧快照缺少字段时也用空值表示没有可回传的原文。
                outgoing["reasoning_content"] = reasoning if isinstance(reasoning, str) else ""
        return payload
