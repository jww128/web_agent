"""The message projection interface consumed by context snapshots."""
from typing import Protocol

from langchain_core.messages import BaseMessage


class HistoryMessageCodec(Protocol):
    def to_storage(self, *, thread_id: str, message: BaseMessage) -> BaseMessage: ...

    def prepare(self, *, thread_id: str, message: BaseMessage) -> BaseMessage: ...
