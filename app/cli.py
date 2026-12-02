from __future__ import annotations
from collections.abc import Sequence
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph
from pathlib import Path
import argparse
import sys
import uuid
from web_agent.app.bootstrap import build_runtime_graph as _build_graph
from web_agent.app.paths import DEFAULT_PATHS
from web_agent.domain.state import State, make_initial_state
from web_agent.observability.events import EventRecorder
from web_agent.observability.graph_events import NodeOutputRecorder
from web_agent.runtime.execution import resume_thread
from web_agent.runtime.message_rebuilder import MessageRebuilder
from web_agent.runtime.node_persistence import NodePersistence
from web_agent.runtime.recovery import RecoveryLoader
from web_agent.runtime.snapshots.review import (
    SNAPSHOT_REVIEW_GRADES,
    set_snapshot_review_grade,
    snapshot_diff_lines,
    snapshot_review_lines,
)
from web_agent.runtime.state_projector import StateProjector
from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore
from web_agent.workflow.entrypoints import _ENTRY_NODES
from web_agent.workflow.initial import _make_initial_state


DEFAULT_RUNTIME_DIRECTORY = DEFAULT_PATHS.runtime_directory

def _non_empty(value: str) -> str:
    value = value.strip()
    if not value:
        raise argparse.ArgumentTypeError("参数不能为空")
    return value


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m web_agent.main",
        description="启动新任务，或从已有任务的恢复点继续运行。",
    )
    parser.add_argument(
        "target", nargs="?", type=_non_empty,
        help="新任务的目标；省略时交互输入",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", metavar="THREAD_ID", type=_non_empty,
        help="恢复指定任务，沿用原有目标和上下文",
    )
    mode.add_argument(
        "--snapshot-reviews", metavar="THREAD_ID", type=_non_empty,
        help="查看任务的轮末事实变化和 Snapshot 评估记录",
    )
    review_action = parser.add_mutually_exclusive_group()
    review_action.add_argument(
        "--compare-rounds", nargs=2, metavar=("BASE", "ROUND"), type=int,
        help="与 --snapshot-reviews 一起使用，对比指定的两个大轮",
    )
    review_action.add_argument(
        "--set-snapshot-grade", nargs=2, metavar=("ROUND", "GRADE"),
        help="与 --snapshot-reviews 一起使用，设置人工复盘等级（ordinary 或 progress）",
    )
    parser.add_argument(
        "--tip", default=None,
        help="新任务的提示；省略时交互输入，可传空字符串",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runtime_directory: Path | None = None,
) -> int:
    """终端入口；返回进程退出码，runtime_directory 可供程序调用时注入。

    正常结束返回 0，运行失败返回 1，参数错误由 argparse 以 2 退出，
    用户中断返回 130。任务结果本身仍以 State.success 表示。
    """
    parser = _make_parser()
    args = parser.parse_args(argv)
    if args.resume is not None and args.target is not None:
        parser.error("target 与 --resume 不能同时使用")
    if args.resume is not None and args.tip is not None:
        parser.error("--resume 不能指定 --tip；恢复时使用已保存的上下文")
    if args.snapshot_reviews is not None and (args.target is not None or args.tip is not None):
        parser.error("--snapshot-reviews 与目标和 --tip 不能同时使用")
    if (args.compare_rounds or args.set_snapshot_grade) and args.snapshot_reviews is None:
        parser.error("快照对比和定级需要 --snapshot-reviews THREAD_ID")
    if args.compare_rounds:
        base_round, later_round = args.compare_rounds
        if not 1 <= base_round < later_round:
            parser.error("--compare-rounds 要求按先后顺序指定两个正整数大轮")
    if args.set_snapshot_grade:
        round_text, grade = args.set_snapshot_grade
        try:
            grade_round = int(round_text)
        except ValueError:
            parser.error("--set-snapshot-grade 要求指定正整数大轮")
        if grade_round < 1 or grade not in SNAPSHOT_REVIEW_GRADES:
            parser.error("--set-snapshot-grade 要求正整数大轮和 ordinary 或 progress 等级")

    target = args.target
    tip = args.tip
    try:
        if args.resume is None and args.snapshot_reviews is None:
            if target is None:
                target = input("任务目标：").strip()
                if not target:
                    parser.error("任务目标不能为空")
            if tip is None:
                tip = input("提示（可留空）：").strip()
    except KeyboardInterrupt:
        print("输入已取消，未创建任务。", file=sys.stderr)
        return 130
    except EOFError:
        print("输入已结束，请通过参数提供任务目标和 --tip。", file=sys.stderr)
        return 2

    try:
        directory = (
            DEFAULT_RUNTIME_DIRECTORY
            if runtime_directory is None
            else Path(runtime_directory)
        )
        if args.snapshot_reviews is not None and not (directory / "events.sqlite3").is_file():
            print("该任务暂无已记录的轮末 Snapshot。", flush=True)
            return 1 if args.compare_rounds or args.set_snapshot_grade else 0
        events = EventStore(
            database_path=directory / "events.sqlite3",
            blob_store=BlobStore(directory / "blobs"),
        )
        if args.snapshot_reviews is not None:
            try:
                if args.set_snapshot_grade:
                    label = set_snapshot_review_grade(events, args.snapshot_reviews, grade_round, grade)
                    lines = [f"第 {grade_round} 大轮 · 人工复盘等级已设为{label}"]
                elif args.compare_rounds:
                    lines = snapshot_diff_lines(events, args.snapshot_reviews, *args.compare_rounds)
                else:
                    lines = snapshot_review_lines(events, args.snapshot_reviews)
            except LookupError as exc:
                print(exc, file=sys.stderr)
                return 1
            print("\n".join(lines), flush=True)
            return 0
        recorder = EventRecorder(events)
        checkpoints = CheckpointStore(events)
        snapshots = ContextSnapshotStore(events.blob_store)
        persistence = NodePersistence(
            event_bridge=NodeOutputRecorder(recorder),
            checkpoint_store=checkpoints,
            state_projector=StateProjector(),
            context_snapshots=snapshots,
        )

        def graph_factory(entry_node: str) -> CompiledStateGraph:
            # Python 语法：闭包捕获本次创建的 persistence，恢复时沿用同一存储。
            return _build_graph(persistence=persistence, entry_node=entry_node)

        if args.resume is not None:
            thread_id = args.resume
            print(f"任务 ID: {thread_id}", flush=True)
            result = resume_thread(
                thread_id=thread_id,
                loader=RecoveryLoader(
                    checkpoint_store=checkpoints,
                    message_rebuilder=MessageRebuilder(events),
                    context_snapshots=snapshots,
                ),
                graph_factory=graph_factory,
            )
        else:
            thread_id = uuid.uuid4().hex
            initial_state = _make_initial_state(
                thread_id=thread_id, target=target, tip=tip
            )
            for message in initial_state["messages"]:
                recorder.record_message(thread_id=thread_id, message=message)

            # 在构建业务图之前发布初始恢复点；首个节点尚未返回也能恢复。
            checkpoints.save(
                thread_id=thread_id,
                checkpoint_key="initial",
                state=initial_state,
                next_node="recon",
                context_ref=snapshots.save(
                    messages=initial_state["messages"],
                    thread_id=thread_id,
                    history_codec=recorder.history_codec,
                ),
            )
            print(f"任务 ID: {thread_id}", flush=True)
            print(
                f"恢复命令: python -m web_agent.main --resume {thread_id}",
                flush=True,
            )
            result = graph_factory("recon").invoke(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
            )

        status = "完成" if result.get("success", False) else "未完成"
        completed = sum(record["outcome"] == "completed" for record in result.get("round_records", []))
        print(f"\n运行结束，任务状态: {status} · 已完成大轮 {completed}", flush=True)
        return 0
    except KeyboardInterrupt:
        print("运行已中断，可使用任务 ID 恢复。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"启动或运行失败: {exc}", file=sys.stderr)
        return 1
