from copy import deepcopy

import pytest

from web_agent.environment_summary import validate_environment_changes


def sequence(ref, baseline=False):
    positions = {"one": 1, "two": 2, "three": 3}
    if ref not in positions:
        raise ValueError("invalid_reference")
    return positions[ref]


def change(before, after, ref, outcome="changed"):
    return {
        "before": {"known": True, "value": before},
        "after": {"known": outcome != "unknown", "value": after},
        "outcome": outcome, "event_ids": [ref],
    }


def entry():
    known = {"known": True, "value": 10, "event_ids": ["two"]}
    return {
        "object_id": "sample", "field": "row_count", "summary": "Count restored.",
        "changes": [change(10, 12, "one"), change(12, 10, "two", "restored")],
        "current_state": {**known, "reason": "confirmed"}, "last_verified_state": known,
    }


def registered(value=10):
    return {"row_count": {"value": value, "verified": True, "evidence_refs": ["two"]}}


def test_restored_state_and_unknown_operation_preserve_history():
    item = entry()
    assert validate_environment_changes([item], registered(), sequence) == [item]
    item["changes"].append(change(10, None, "three", "unknown"))
    original = deepcopy(item)
    checked, = validate_environment_changes([item], registered(), sequence)
    assert checked["current_state"]["known"] is False
    assert checked["current_state"]["reason"] == "missing_result"
    assert checked["last_verified_state"] == item["last_verified_state"]
    assert checked["changes"] == item["changes"]
    assert item == original


def test_conflicting_checkpoint_value_is_unknown_and_keeps_both_records():
    item = entry()
    checked, = validate_environment_changes([item], registered(9), sequence)
    assert checked["current_state"]["reason"] == "conflicting_evidence"
    assert checked["current_state"]["known"] is False
    assert checked["last_verified_state"]["value"] == 9
    assert checked["changes"][-1]["after"]["value"] == 10


def test_conflicting_history_preserves_values_and_marks_current_unknown():
    item = entry()
    item["changes"][1]["before"]["value"] = 99
    checked, = validate_environment_changes([item], registered(), sequence)
    assert checked["current_state"]["reason"] == "conflicting_evidence"
    assert checked["changes"][1]["before"]["value"] == 99


@pytest.mark.parametrize("environment", [{}, {"row_count": {"verified": False, "value": 10}}])
def test_unverified_environment_cannot_become_known(environment):
    checked, = validate_environment_changes([entry()], environment, sequence)
    assert checked["current_state"]["reason"] == "insufficient_evidence"


@pytest.mark.parametrize("mutation", ["reverse", "duplicate", "missing", "known", "last"])
def test_rejects_invalid_order_references_or_state(mutation):
    item = entry()
    if mutation == "reverse":
        item["changes"].reverse()
    elif mutation == "duplicate":
        item["changes"][1]["event_ids"] = ["one"]
    elif mutation == "missing":
        item["current_state"]["event_ids"] = ["missing"]
    elif mutation == "known":
        item["changes"][0]["before"] = {"known": False, "value": 12}
    else:
        item["last_verified_state"] = {"known": True, "value": 12, "event_ids": ["one"]}
    with pytest.raises(ValueError):
        validate_environment_changes([item], registered(), sequence)


def test_known_null_is_distinct_from_unknown():
    item = entry()
    item["changes"] = [change(10, None, "two")]
    item["current_state"]["value"] = None
    item["last_verified_state"] = {"known": True, "value": None, "event_ids": ["two"]}
    checked, = validate_environment_changes([item], registered(None), sequence)
    assert checked["current_state"]["known"] is True
