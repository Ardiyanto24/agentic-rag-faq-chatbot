from __future__ import annotations
import re

def sanitize_key(s: str, fallback: str = "general") -> str:
    """
    Make a stable key usable for:
    - Chroma collection suffix
    - BM25 filename
    Rules:
    - lowercase
    - spaces -> underscore
    - non [a-z0-9._-] -> underscore
    - collapse multiple underscores
    - trim leading/trailing non-alnum
    - min length 3
    """
    s = (s or "").strip().lower()
    s = s.replace(" ", "_")
    s = re.sub(r"[^a-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s)             # IMPORTANT: collapse repeats
    s = re.sub(r"^[^a-z0-9]+", "", s)
    s = re.sub(r"[^a-z0-9]+$", "", s)
    if len(s) < 3:
        s = fallback
    return s