from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


class ParseError(Exception):
    pass


def parse_json_strict(text: str) -> Dict[str, Any]:
    """
    Try strict JSON parse. If model wraps JSON in text, attempt to extract the first {...} block.
    """
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        # extract first JSON object
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ParseError("No JSON object found in text.")
        try:
            return json.loads(m.group(0))
        except Exception as e:
            raise ParseError(f"Invalid JSON: {e}")


def parse_yes_no(text: str) -> str:
    t = (text or "").strip().upper()
    if t == "YES":
        return "YES"
    if t == "NO":
        return "NO"
    # try to find YES/NO inside
    m = re.search(r"\b(YES|NO)\b", t)
    if m:
        return m.group(1)
    raise ParseError(f"Grader output must be YES/NO only. Got: {text!r}")


def parse_sub_queries(text: str, max_n: int = 4) -> List[str]:
    obj = parse_json_strict(text)
    sq = obj.get("sub_queries", [])
    if not isinstance(sq, list):
        raise ParseError("sub_queries must be a list.")
    sq = [str(x).strip() for x in sq if str(x).strip()]
    return sq[:max_n] if sq else []


def parse_rewrites(text: str, max_n: int = 2) -> List[str]:
    obj = parse_json_strict(text)
    rw = obj.get("rewrites", [])
    if not isinstance(rw, list):
        raise ParseError("rewrites must be a list.")
    rw = [str(x).strip() for x in rw if str(x).strip()]
    return rw[:max_n] if rw else []


def parse_rerank_scores(text: str) -> List[Tuple[str, float]]:
    obj = parse_json_strict(text)
    scores = obj.get("scores", [])
    if not isinstance(scores, list):
        raise ParseError("scores must be a list.")
    out: List[Tuple[str, float]] = []
    for item in scores:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id", "")).strip()
        score = item.get("score", None)
        if not doc_id:
            continue
        try:
            s = float(score)
        except Exception:
            continue
        # clamp 0-10
        s = max(0.0, min(10.0, s))
        out.append((doc_id, s))
    if not out:
        raise ParseError("No valid rerank scores parsed.")
    return out