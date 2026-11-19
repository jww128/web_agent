import pytest

from web_agent.event_store import BlobStore, EventStore, EventType
from web_agent.snapshot_review import snapshot_review_lines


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
    from web_agent.main import main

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
