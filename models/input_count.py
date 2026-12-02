"""DeepSeek V4.1 文本请求的离线计数。部署资产固定在本地，运行时直接读取。"""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

from web_agent.shared.input_budget import COUNT_METHOD
from web_agent.app.paths import DEFAULT_PATHS


ASSET_DIRECTORY = DEFAULT_PATHS.counter_assets
ENCODER_SHA256 = "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2"
TOKENIZER_SHA256 = "81f64d1248a68ce3663e07ab3ee48b851e5df0e32d27cb98e4c9a268151e8d99"
MODEL_NAMES = frozenset({"deepseek-flash", "deepseek-v4-flash"})


def _verified_file(path: Path, expected_hash: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"计数资产校验失败：{path.name}")
    return data


@lru_cache(maxsize=1)
def load_deepseek_counter():
    """加载已验证的官方编码器与词表。返回接受 SDK 请求结构的计数函数。"""
    from tokenizers import Tokenizer

    encoder_path = ASSET_DIRECTORY / "encoding.py"
    source = _verified_file(encoder_path, ENCODER_SHA256)
    tokenizer_json = _verified_file(ASSET_DIRECTORY / "tokenizer.json", TOKENIZER_SHA256)
    encoder = ModuleType("_deepseek_v41_reference_encoding")
    exec(compile(source, str(encoder_path), "exec"), encoder.__dict__)
    tokenizer = Tokenizer.from_str(tokenizer_json.decode("utf-8"))

    def count(payload: dict) -> int:
        messages = [dict(message) for message in payload["messages"]]
        if not messages or any(
            message.get("role") not in {"system", "user", "assistant", "tool"}
            or not isinstance(message.get("content"), (str, type(None)))
            for message in messages
        ):
            raise ValueError("本地计数仅处理文本消息")
        extra = payload.get("extra_body") or {}
        thinking = (extra.get("thinking") or payload.get("thinking") or {}).get("type", "enabled")
        if thinking not in {"enabled", "disabled"}:
            raise ValueError("无法识别思考模式")
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        # 官方参考编码器从第一条系统消息读取 API 顶层工具与输出格式。
        tools = extra.get("tools", payload.get("tools"))
        if tools:
            messages[0]["tools"] = tools
        response_format = extra.get("response_format", payload.get("response_format"))
        if response_format:
            messages[0]["response_format"] = response_format
        prompt = encoder.encode_messages(
            messages,
            thinking_mode="thinking" if thinking == "enabled" else "chat",
            reasoning_effort=extra.get("reasoning_effort", payload.get("reasoning_effort")),
        )
        return len(tokenizer.encode(prompt, add_special_tokens=False).ids)

    return count


def model_input_counter(model):
    """绑定和实际调用相同的 SDK 序列化参数。资产缺失时由窗口检查回退。"""
    sdk_model = getattr(model, "bound", model)
    if (
        getattr(sdk_model, "model_name", None) not in MODEL_NAMES
        or not callable(getattr(sdk_model, "_get_request_payload", None))
        or urlsplit(getattr(sdk_model, "api_base", "") or "").hostname != "api.deepseek.com"
    ):
        return None
    kwargs = getattr(model, "kwargs", {})
    try:
        count_payload = load_deepseek_counter()
    except (OSError, ImportError, ValueError, RuntimeError, SyntaxError) as exc:
        logging.getLogger(__name__).info("DeepSeek 本地计数不可用：%s", type(exc).__name__)
        return None

    def count(messages) -> int:
        payload = sdk_model._get_request_payload(messages, **kwargs)
        return count_payload(payload)

    return count
