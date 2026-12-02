from langchain_core.messages import AIMessage

from web_agent.observability.console import show_model_usage
from web_agent.observability.rollback_console import show_rollback_progress


def test_secondary_usage_displays_counts_without_serialized_summary(capsys):
    reply = AIMessage(
        content="synthetic-summary-body", additional_kwargs={"reasoning_content": "synthetic-private-field"},
        usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
                        "input_token_details": {"cache_read": 500}, "output_token_details": {"reasoning": 20}},
    )
    show_model_usage(reply)
    output = capsys.readouterr().out
    assert "输入 1,000 · 输出 200 · 推理 20 token · 缓存命中率 50.0%" in output
    assert "synthetic-summary-body" not in output and "synthetic-private-field" not in output


def test_snapshot_reason_is_displayed_on_one_line(capsys):
    show_rollback_progress("snapshot_review", {"record": {
        "status": "reviewed", "progress": True, "eligible": True,
        "reason": "Confirmed\nlocal\x1b record",
    }})
    output = capsys.readouterr().out
    assert "有阶段性进展 · 可回退" in output
    assert "理由 · Confirmed local record" in output
    assert "\x1b" not in output
