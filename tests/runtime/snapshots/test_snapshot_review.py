import pytest

from web_agent.storage.checkpoint import CheckpointStore
from web_agent.storage.context_snapshot import ContextSnapshotStore
from web_agent.storage.events import BlobStore, EventStore, EventType
from web_agent.runtime.snapshots.review import snapshot_review_lines


THREAD = "fixture-task"


@pytest.fixture
def events(tmp_path):
    return EventStore(tmp_path / "events.sqlite3", BlobStore(tmp_path / "blobs"))


def add_snapshot(events, round_number, fact_ids, scan_status="scanned"):
    content = {"schema_version": 1, "round": round_number, "fact_ids": fact_ids}
    if scan_status is not None:
        content["fact_scan_status"] = scan_status
    return events.append(
        thread_id=THREAD, event_type=EventType.ROUND_SNAPSHOT,
        dedupe_key=f"round-snapshot:{round_number}",
        content=content,
    )


def test_report_counts_additions_from_scanned_snapshots_and_preserves_reviews(events, capsys):
    from web_agent.app.cli import main

    snapshots = [
        add_snapshot(events, round_number, fact_ids)
        for round_number, fact_ids in enumerate(
            [["a", "b"], ["b", "a"], ["a"], ["a"], ["a"], ["a", "c"]], start=1,
        )
    ]
    events.append(
        thread_id=THREAD, event_type=EventType.ROUND_SNAPSHOT_REVIEW,
        content={
            "snapshot_id": snapshots[2].event_id, "round": 3, "status": "reviewed",
            "progress": True, "reason": "Sample import confirmed",
            "evidence": [{"fact_id": "a", "summary": "120 rows", "evidence_refs": ["fixture-result"]}],
        },
    )

    before = list(events.iter_events(THREAD))
    lines = snapshot_review_lines(events, THREAD)

    assert [line for line in lines if line.startswith("事实 ·")] == [
        "事实 · 当前 2 条 · 从此轮建立比较基线",
        "事实 · 有效 2 条 · 新增 0 条 · 连续 1 大轮无新增",
        "事实 · 有效 1 条 · 新增 0 条 · 连续 2 大轮无新增",
        "事实 · 有效 1 条 · 新增 0 条 · 连续 3 大轮无新增",
        "事实 · 有效 1 条 · 新增 0 条 · 连续 4 大轮无新增",
        "事实 · 有效 2 条 · 新增 1 条 · 连续 0 大轮无新增",
    ]
    assert lines.count("采集 · 已扫描") == len(snapshots)
    assert lines.count("复盘提示 · 连续 3 大轮无新增事实") == 1
    assert lines.index("复盘提示 · 连续 3 大轮无新增事实") == lines.index(
        f"第 4 大轮 · Snapshot {snapshots[3].event_id}"
    ) + 3
    assert lines.index("理由 · Sample import confirmed") > lines.index(
        f"第 3 大轮 · Snapshot {snapshots[2].event_id}"
    )
    assert "依据 · a · 120 rows · fixture-result" in lines
    assert main(["--snapshot-reviews", THREAD], runtime_directory=events.database_path.parent) == 0
    assert capsys.readouterr().out.splitlines() == lines
    assert list(events.iter_events(THREAD)) == before


def test_missing_round_breaks_the_observation_streak(events):
    for round_number in (3, 4, 6, 7):
        add_snapshot(events, round_number, [])

    lines = snapshot_review_lines(events, THREAD)
    assert [line for line in lines if line.startswith("事实 ·")] == [
        "事实 · 当前 0 条 · 从此轮建立比较基线",
        "事实 · 有效 0 条 · 新增 0 条 · 连续 1 大轮无新增",
        "事实 · 当前 0 条 · 从此轮建立比较基线",
        "事实 · 有效 0 条 · 新增 0 条 · 连续 1 大轮无新增",
    ]


@pytest.mark.parametrize(("status", "label"), [
    ("disabled", "采集 · 未启用"),
    ("unknown", "采集 · 状态未知"),
    (None, "采集 · 状态未知"),
])
def test_unobserved_rounds_break_the_streak(events, status, label):
    for round_number in range(1, 4):
        add_snapshot(events, round_number, [])
    for round_number in range(4, 8):
        add_snapshot(events, round_number, [], scan_status=status)
    add_snapshot(events, 8, [])
    add_snapshot(events, 9, [])

    lines = snapshot_review_lines(events, THREAD)

    assert lines.count(label) == 4
    assert [line for line in lines if line.startswith("事实 ·")] == [
        "事实 · 当前 0 条 · 从此轮建立比较基线",
        "事实 · 有效 0 条 · 新增 0 条 · 连续 1 大轮无新增",
        "事实 · 有效 0 条 · 新增 0 条 · 连续 2 大轮无新增",
        *["事实 · 当前 0 条"] * 4,
        "事实 · 当前 0 条 · 从此轮建立比较基线",
        "事实 · 有效 0 条 · 新增 0 条 · 连续 1 大轮无新增",
    ]
    assert "复盘提示 · 连续 3 大轮无新增事实" not in lines


def test_unknown_task_reports_no_snapshots(events):
    assert snapshot_review_lines(events, THREAD) == ["该任务暂无已记录的轮末 Snapshot。"]


def test_compare_selected_rounds_uses_their_committed_facts(events, capsys):
    from web_agent.app.cli import main

    checkpoints = CheckpointStore(events)
    context_ref = ContextSnapshotStore(events.blob_store).save(messages=[])
    for round_number, state in (
        (1, {"facts": {"old": {
            "kind": "verified", "summary": "Old record", "evidence_refs": ["old-source"],
        }}}),
        (3, {"fact_scan_status": "scanned", "facts": {"new": {
            "kind": "verified", "summary": "Corrected\nrecord", "evidence_refs": ["new-source"],
        }}}),
    ):
        saved = checkpoints.save(
            thread_id=THREAD, checkpoint_key=f"fixture-{round_number}",
            state={**state, "tier": round_number}, next_node=None,
            context_ref=context_ref, round_snapshot_pending=True,
        )
        checkpoints.ensure_round_snapshot(thread_id=THREAD, checkpoint_event_id=saved.event_id)

    before = list(events.iter_events(THREAD))
    directory = events.database_path.parent
    assert main(["--snapshot-reviews", THREAD, "--compare-rounds", "1", "3"], runtime_directory=directory) == 0
    output = capsys.readouterr().out
    assert "采集 状态未知 · 有效事实 1 条" in output
    assert "采集 已扫描 · 有效事实 1 条" in output
    assert "新增 · 1 条\n  new · Corrected record · new-source" in output
    assert "退出有效集合 · 1 条\n  old · Old record · old-source" in output
    assert main(["--snapshot-reviews", THREAD, "--compare-rounds", "1", "2"], runtime_directory=directory) == 1
    assert "第 2 大轮暂无已记录的 Snapshot" in capsys.readouterr().err
    assert list(events.iter_events(THREAD)) == before


def test_manual_grade_keeps_original_snapshot_and_model_opinion(events, capsys):
    from web_agent.app.cli import main

    snapshot = add_snapshot(events, 1, [])
    add_snapshot(events, 2, [])
    events.append(
        thread_id=THREAD, event_type=EventType.ROUND_SNAPSHOT_REVIEW,
        content={
            "snapshot_id": snapshot.event_id, "round": 1, "status": "reviewed",
            "progress": True, "reason": "Sample import confirmed", "evidence": [],
        },
    )
    original = list(events.iter_events(THREAD))
    directory = events.database_path.parent

    def set_grade(round_number, grade, *, thread_id=THREAD):
        args = ["--snapshot-reviews", thread_id, "--set-snapshot-grade", str(round_number), grade]
        return main(args, runtime_directory=directory)

    assert set_grade(1, "progress", thread_id="another-fixture") == 1
    assert set_grade(2, "progress") == 0
    assert "复盘等级 · 进展性快照（人工）" in snapshot_review_lines(events, THREAD)
    assert set_grade(2, "ordinary") == 0
    assert set_grade(1, "ordinary") == 0

    lines = snapshot_review_lines(events, THREAD)
    assert lines.count("复盘等级 · 普通快照（人工）") == 2
    assert "复盘等级 · 进展性快照（人工）" not in lines
    assert "模型意见 · 有阶段性进展" in lines
    assert "理由 · Sample import confirmed" in lines
    stored = list(events.iter_events(THREAD))
    assert stored[:len(original)] == original
    assert [event.event_type for event in stored[len(original):]] == [EventType.ROUND_SNAPSHOT_REVIEW_GRADE] * 3
    assert list(events.iter_events("another-fixture")) == []


@pytest.mark.parametrize("args", [
    ["--compare-rounds", "1", "2"],
    ["--snapshot-reviews", THREAD, "--compare-rounds", "2", "1"],
    ["--snapshot-reviews", THREAD, "--set-snapshot-grade", "1", "unrecognized"],
    ["--snapshot-reviews", THREAD, "--set-snapshot-grade", "0", "ordinary"],
])
def test_invalid_snapshot_action_is_rejected_before_storage(tmp_path, args):
    from web_agent.app.cli import main

    directory = tmp_path / "runtime"
    with pytest.raises(SystemExit) as error:
        main(args, runtime_directory=directory)
    assert error.value.code == 2
    assert not directory.exists()
