"""Token-bounded incremental batches for one summary transaction."""

from __future__ import annotations

from collections import deque

from web_agent.shared.json_bounds import clip_text

SUMMARY_EXTRA = {"thinking": {"type": "disabled"}, "response_format": {"type": "json_object"}}
FLASH_CONTEXT = 1_000_000
FLASH_OUTPUT = 393_216


class SummaryBatchError(ValueError):
    pass


def fold_summary_groups(groups, previous, *, build, run, resize, input_limit):
    """Shared ordered budget packing; callers choose loss policy and persistence."""
    pending = deque(groups)
    if not pending:
        _, measured = build([], previous)
        if measured.guard_tokens > input_limit:
            raise SummaryBatchError("summary_input_too_large")
        return run([], previous)
    while pending:
        _, fixed = build([], previous)
        if fixed.guard_tokens > input_limit:
            raise SummaryBatchError("summary_input_too_large")
        batch = []
        while pending:
            group = pending[0]
            _, measured = build([*batch, group], previous)
            if measured.guard_tokens > input_limit:
                if batch:
                    break
                replacements = resize(group, previous)
                if not replacements or replacements == [group]:
                    raise SummaryBatchError("summary_input_too_large")
                pending.popleft()
                pending.extendleft(reversed(replacements))
                continue
            batch.append(pending.popleft())
        previous = run(batch, previous)
    return previous


def message_groups(history):
    groups = []
    index = 0
    while index < len(history):
        item = history[index]["message"]
        calls = item["data"].get("tool_calls", ()) if item["type"] == "ai" else ()
        end = index + 1 + len(calls)
        groups.append(history[index:end])
        index = end
    return groups


def _shorten(group, allowance):
    size = max(16, allowance // max(1, len(group)))
    shortened = []
    for entry in group:
        original = entry["message"]
        fields = original["data"]
        text = fields.get("content")
        data = {"content": clip_text(text, size) if isinstance(text, str) else "",
                "omitted_from_input": True}
        for key in ("name", "tool_call_id"):
            if fields.get(key):
                data[key] = clip_text(str(fields[key]), 192)
        shortened.append({"reference": entry["reference"], "message": {"type": original["type"], "data": data}})
    return shortened


def summarize_batches(history, previous, *, make_request, measure, invoke, input_limit, emergency):
    groups = message_groups(history)

    def build(batch, summary):
        request = make_request([item for group in batch for item in group], summary)
        return request, measure(request)

    def run(batch, summary, *, retry=True):
        request, measured = build(batch, summary)
        if measured.guard_tokens > input_limit:
            raise SummaryBatchError("summary_input_too_large")
        try:
            return invoke(request, measured)
        except SummaryBatchError:
            if not retry or emergency:
                raise
            if len(batch) > 1:
                middle = len(batch) // 2
                summary = run(batch[:middle], summary, retry=False)
                return run(batch[middle:], summary, retry=False)
            reduced = [_shorten(batch[0], min(384, input_limit // 16))]
            _, reduced_measurement = build(reduced, summary)
            if reduced_measurement.guard_tokens >= measured.guard_tokens:
                raise
            return run(reduced, summary, retry=False)

    if not groups:
        return run([], previous, retry=False)
    if emergency:
        _, measured = build(groups, previous)
        if measured.guard_tokens <= input_limit:
            return run(groups, previous, retry=False)

    def resize(group, summary):
        allowance = min(8192, input_limit // 2)
        while allowance >= 16:
            reduced = _shorten(group, allowance)
            _, measured = build([reduced], summary)
            if measured.guard_tokens <= input_limit:
                return [reduced]
            allowance //= 2
        raise SummaryBatchError("summary_input_too_large")

    return fold_summary_groups(groups, previous, build=build, run=run, resize=resize, input_limit=input_limit)
