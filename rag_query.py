"""Deterministic, bounded query assembly; no model, archive or tool calls."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from web_agent.rag_client import RagSettings


@dataclass(frozen=True, slots=True)
class PreparedRagQuery:
    status: str
    text: str = ""
    fact_ids: tuple[str, ...] = ()
    truncated_fields: tuple[str, ...] = ()


def _clip(text, limit):
    if len(text) <= limit:
        return text, False
    return (text[:limit - 1] + "…" if limit else ""), True


def build_rag_query(state: Mapping, settings: RagSettings | None = None) -> PreparedRagQuery:
    """Caller supplies committed state; this function neither admits nor changes facts.

    At the default 1000 characters, budgets are 600/150/150 plus 100 for labels.
    A configured total redistributes the same proportions without filling empty sections.
    """
    settings = settings or RagSettings()
    available = settings.query_max_chars - min(100, settings.query_max_chars // 2)
    fact_budget = available * 2 // 3
    background_budget = available // 6
    leads_budget = available - fact_budget - background_budget
    facts = state.get("facts", {})
    facts = facts if isinstance(facts, Mapping) else {}
    verified = {key: fact for key, fact in facts.items() if isinstance(key, str)
                and isinstance(fact, Mapping) and fact.get("kind") == "verified"}
    superseded = {key for fact in verified.values()
                  for key in (fact.get("supersedes") if isinstance(fact.get("supersedes"), list) else [])
                  if isinstance(key, str)}
    ordered = sorted(((key, fact) for key, fact in verified.items() if key not in superseded),
                     key=lambda item: (str(item[1].get("created_at", "")), item[0]), reverse=True)
    lines, selected, truncated = [], [], []
    remaining = fact_budget
    for key, fact in ordered:
        text = fact.get("summary")
        if not isinstance(text, str) or not text.strip():
            continue
        separator = 1 if lines else 0
        if remaining <= separator:
            truncated.append("facts")
            break
        fitted, clipped = _clip(text.strip(), remaining - separator)
        lines.append(fitted)
        selected.append(key)
        remaining -= len(fitted) + separator
        if clipped:
            truncated.append("facts")
    summary = state.get("summary", "")
    try:
        summary = json.loads(summary) if isinstance(summary, str) else {}
    except (ValueError, RecursionError):
        summary = {}
    if not isinstance(summary, dict):
        summary = {}
    sections = []
    if lines:
        sections.append("已有观察：\n" + "\n".join(lines))
    for field, label, budget in (("target_info", "历史背景（摘要）", background_budget),
                                 ("leads", "待确认线索（摘要）", leads_budget)):
        value = summary.get(field)
        if isinstance(value, str) and value.strip() and budget:
            fitted, clipped = _clip(value.strip(), budget)
            sections.append(label + "：\n" + fitted)
            if clipped:
                truncated.append(field)
    text = "\n\n".join(sections)
    return PreparedRagQuery("ready" if text else "insufficient_context", text=text,
                            fact_ids=tuple(selected), truncated_fields=tuple(dict.fromkeys(truncated)))
