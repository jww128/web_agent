"""Default observation contracts; importing this module never loads tools."""

import json


# These are observations of returned data, not assertions of task completion.
DEFAULT_FACT_FIELDS = {
    "http_request": ("status", "text", "flag_found"),
    "raw_http_request": ("status", "text", "flag_found"),
    "source_reader": ("status", "lines", "flag_found"),
    "browser": ("title", "text", "flag_found"),
}


def fact_field_registry(value):
    registry = json.loads(value) if value else {}
    if not isinstance(registry, dict) or any(
        not isinstance(name, str) or not name or not isinstance(fields, list)
        or any(not isinstance(field, str) or not field for field in fields)
        for name, fields in registry.items()
    ):
        raise ValueError("WEB_AGENT_FACT_FIELDS must be a JSON object of field-name arrays")
    return {name: tuple(dict.fromkeys(fields)) for name, fields in registry.items()}


def configured_fact_fields(value):
    """Unset/blank uses defaults; an explicit JSON object replaces them."""
    return dict(DEFAULT_FACT_FIELDS) if value is None or not value.strip() else fact_field_registry(value)
