import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from web_agent import state_projector
from web_agent.graph import build_graph
import uuid
from web_agent.state import make_initial_state
from pathlib import Path
from web_agent.event_recorder import EventRecorder
from web_agent.event_store import BlobStore, EventStore
from web_agent.graph_event_bridge import NodeOutputRecorder
from web_agent.checkpoint import CheckpointStore
from web_agent.node_persistence import NodePersistence
from web_agent.state_projector import StateProjector
from web_agent.context_snapshot import ContextSnapshotStore

SYSTEM_PROMPT = """
你是 CTF Web 安全解题 Agent。工作流程：
1. recon 阶段：先抓首页源码/响应头，扫目录，用浏览器看页面——收集信息，不要急着攻击。
2. analyze 阶段：基于发现输出攻击计划。
3. exploit 阶段：按计划构造 payload 测试（用 raw_http_request 发你构造的请求），
   需要跑脚本用 run_python_in_docker，需要审计源码用 source_reader，需要页面交互用 browser。
4. 目标 flag 格式为 flag{...} 或 ctfshow{...}，一旦发现立即停止并报告。
5. 当你对目标的漏洞类型不确定、或连续攻击尝试无进展时，调用 knowledge_retrieve
   检索相似攻击经验（输入当前情况的描述），再按检索到的利用步骤继续。
只对授权目标操作。"""

def main():
    load_dotenv()
    target = sys.argv[1] if len(sys.argv) > 1 else input("目标 URL: ").strip()
    tip=input("提示：").strip()

    thread_id=uuid.uuid4().hex
    config={"configurable":{"thread_id": thread_id}}
    runtime_directory=(
        Path(__file__).resolve().parents[1]
        / ".runtime"
    )
    event_store=EventStore(
        database_path=(
            runtime_directory / "events.sqlite3"
        ),
        blob_store=BlobStore(
            runtime_directory / "blobs"
        )
    )
    event_recorder=EventRecorder(event_store)
    event_bridge=NodeOutputRecorder(event_recorder)

    checkpoint_store=CheckpointStore(
        event_store
    )
    state_projector=StateProjector()
    persistence=NodePersistence(
        event_bridge=event_bridge,
        checkpoint_store=checkpoint_store,
        state_projector=state_projector,
        context_snapshots=ContextSnapshotStore(
            event_store.blob_store
        )
    )

    app=build_graph(
        persistence=persistence,
    )

    initial_message=[
        SystemMessage(
            id=f"{thread_id}:initial-system",
            content=SYSTEM_PROMPT,
        ),
        HumanMessage(
            id=f"{thread_id}:initial-user",
            content=(
                f"目标: {target}，提示: {tip},"
                "请开始分析并尝试获取 flag。"
            )
        )
    ]
    for message in initial_message:
        event_recorder.record_message(
            thread_id=thread_id,
            message=message,
        )
    initial_state=make_initial_state(
        target=target,
        goal="获取目标中的有效flag",
        messages=initial_message,
    )

    result=app.invoke(
        initial_state,
        config=config,
    )