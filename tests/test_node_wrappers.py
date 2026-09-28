from langchain_core.messages import SystemMessage

from web_agent.event_recorder import EventRecorder
from web_agent.event_store import BlobStore, EventStore
from web_agent.graph_event_bridge import NodeOutputRecorder
from web_agent.node_wrappers import wrap_function_node
from web_agent.state import make_initial_state


def test_wrapped_function_records_output(tmp_path):
    store = EventStore(
        database_path=tmp_path / "events.sqlite3",
        blob_store=BlobStore(tmp_path / "blobs"),
    )

    bridge = NodeOutputRecorder(
        EventRecorder(store)
    )

    def example_node(state):
        return {
            "messages": [
                SystemMessage(content="节点输出")
            ]
        }

    wrapped = wrap_function_node(
        node_name="example",
        node=example_node,
        bridge=bridge,
    )

    state = make_initial_state(
        target="http://challenge.local",
        goal="获取 flag",
        messages=[],
    )

    update = wrapped(
        state,
        {
            "configurable": {
                "thread_id": "thread-1",
            }
        },
    )

    assert update["messages"][0].content == "节点输出"

    events = list(store.iter_events("thread-1"))
    assert len(events) == 1
    assert store.load_content(events[0]) == "节点输出"