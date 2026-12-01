"""Validate environment history without modifying the committed environment."""

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any


_REASONS = {"confirmed", "missing_result", "conflicting_evidence", "insufficient_evidence"}


def _shape(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("invalid_environment_summary")


def _value(state):
    if type(state.get("known")) is not bool or (not state["known"] and state.get("value") is not None):
        raise ValueError("invalid_environment_summary")
    json.dumps(state["value"], allow_nan=False)


def _same_value(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _references(refs, sequence, baseline=False):
    if (
        not isinstance(refs, list) or not refs
        or any(not isinstance(ref, str) or not ref for ref in refs)
        or len(set(refs)) != len(refs)
    ):
        raise ValueError("invalid_reference")
    positions = [sequence(ref, baseline) for ref in refs]
    if positions != sorted(positions):
        raise ValueError("invalid_environment_order")
    return positions


def validate_environment_changes(
    entries: list, environment: Mapping[str, Any], event_sequence: Callable[[str, bool], int],
) -> list[dict[str, Any]]:
    """Return validated history with conservative current-state projections."""
    result = deepcopy(entries)
    seen_fields = set()
    for entry in result:
        _shape(entry, ("object_id", "field", "summary", "changes", "current_state", "last_verified_state"))
        if any(not isinstance(entry[key], str) or not entry[key].strip() for key in ("object_id", "field", "summary")):
            raise ValueError("invalid_environment_summary")
        if entry["field"] in seen_fields:
            raise ValueError("invalid_environment_summary")
        seen_fields.add(entry["field"])
        changes = entry["changes"]
        if not isinstance(changes, list) or not changes:
            raise ValueError("invalid_environment_summary")
        previous_end = 0
        previous_after = None
        history_conflict = False
        latest_confirmed = None
        for change in changes:
            _shape(change, ("before", "after", "outcome", "event_ids"))
            for key in ("before", "after"):
                _shape(change[key], ("known", "value"))
                _value(change[key])
            outcome = change["outcome"]
            if outcome not in ("changed", "restored", "unknown"):
                raise ValueError("invalid_environment_summary")
            if change["after"]["known"] != (outcome != "unknown"):
                raise ValueError("invalid_environment_summary")
            positions = _references(change["event_ids"], event_sequence)
            if positions[0] <= previous_end:
                raise ValueError("invalid_environment_order")
            previous_end = positions[-1]
            if (
                previous_after is not None and previous_after["known"] and change["before"]["known"]
                and not _same_value(previous_after["value"], change["before"]["value"])
            ):
                history_conflict = True
            previous_after = change["after"]
            if outcome != "unknown":
                latest_confirmed = {**change["after"], "event_ids": change["event_ids"]}

        current = entry["current_state"]
        last = entry["last_verified_state"]
        _shape(current, ("known", "value", "reason", "event_ids"))
        _shape(last, ("known", "value", "event_ids"))
        _value(current)
        _value(last)
        if (
            not isinstance(current["reason"], str) or current["reason"] not in _REASONS
            or current["known"] != (current["reason"] == "confirmed")
        ):
            raise ValueError("invalid_environment_summary")
        _references(current["event_ids"], event_sequence, baseline=True)
        if last["known"]:
            _references(last["event_ids"], event_sequence, baseline=True)
        elif last["event_ids"] != []:
            raise ValueError("invalid_environment_summary")
        if latest_confirmed is not None and last != latest_confirmed:
            raise ValueError("invalid_environment_summary")

        latest = changes[-1]
        reason = None
        refs = list(dict.fromkeys([*current["event_ids"], *latest["event_ids"]]))
        if latest["outcome"] == "unknown":
            reason = "missing_result"
        elif current["known"] and not _same_value(current["value"], latest["after"]["value"]):
            reason = "conflicting_evidence"
        registered = environment.get(entry["field"])
        if isinstance(registered, dict) and registered.get("verified") is True:
            source_refs = registered.get("evidence_refs", [])
            _references(source_refs, event_sequence, baseline=True)
            refs = list(dict.fromkeys([*refs, *source_refs]))
            if not _same_value(registered.get("value"), last["value"]) or not last["known"]:
                reason = "conflicting_evidence"
                entry["last_verified_state"] = {
                    "known": True, "value": deepcopy(registered.get("value")), "event_ids": list(source_refs),
                }
        else:
            reason = reason or "insufficient_evidence"
        if history_conflict:
            reason = "conflicting_evidence"
        if reason:
            refs.sort(key=lambda ref: event_sequence(ref, True))
            entry["current_state"] = {"known": False, "value": None, "reason": reason, "event_ids": refs}
    return result
