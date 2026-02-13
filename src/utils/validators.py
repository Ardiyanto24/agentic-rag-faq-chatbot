from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return str(x)


def assert_required_fields(item: Dict[str, Any], required: Iterable[str]) -> Tuple[bool, List[str]]:
    missing = [k for k in required if k not in item]
    return (len(missing) == 0, missing)