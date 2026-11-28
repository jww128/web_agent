from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek

from web_agent.shared.message_groups import _validate_tool_pairs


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
