"""JSON UTF-8 size accounting and bounded text/row projections."""
import json

def json_bytes(value) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))

def clip_text(text: str, limit: int) -> str:
    """Fit a text field including JSON escapes and UTF-8 bytes."""
    text = text[:limit].encode("utf-8", errors="replace").decode("utf-8")
    if json_bytes(text) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if json_bytes(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]

def bounded_rows(rows, limit: int) -> list:
    """Take whole rows in the priority order chosen by the calling tool."""
    selected = []
    size = 2  # JSON list brackets
    for row in rows:
        cost = json_bytes(row) + (2 if selected else 0)
        if size + cost > limit:
            break
        size += cost
        selected.append(row)
    return selected
