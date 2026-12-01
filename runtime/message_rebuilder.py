from __future__ import annotations
from langchain_core.messages import BaseMessage,messages_from_dict
from web_agent.storage.events import EventStore,EventType
from web_agent.storage.history.codec import _HistoryMessageCodec

class MessageRebuilder:
    def __init__(self,event_store: EventStore):
        self.event_store = event_store
        self.history_codec = _HistoryMessageCodec(event_store)

    def load_messages(
            self,
            *,
            thread_id: str,
            end_sequence: int | None = None,
    )->list[BaseMessage]:
        messages:list[BaseMessage] = []

        for event in self.event_store.iter_events(
            thread_id,
            end_sequence=end_sequence,
        ):
            if event.event_type!=EventType.MESSAGE_SNAPSHOT:
                continue
            payload=self.event_store.load_content(event)

            if not isinstance(payload,dict):
                raise ValueError(
                    f"invalid message snapshot: {event.event_id}"
                )

            restored=messages_from_dict([payload])
            messages.append(self.history_codec.prepare(thread_id=thread_id, message=restored[0]))

        return messages
