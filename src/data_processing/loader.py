from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.utils.logger import get_logger
from src.utils.validators import safe_str

log = get_logger(__name__)


@dataclass
class FAQRecord:
    id: str
    category: str
    sub_category: str
    question: str
    answer: str
    raw_source: str  # filename


def _extract_items(payload: Any) -> List[Dict[str, Any]]:
    # payload bisa list langsung
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]

    # payload bisa dict dengan key tertentu
    if isinstance(payload, dict):
        for key in ["items", "faqs", "data", "records"]:
            v = payload.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]

        # fallback: jika dict itu sendiri terlihat seperti 1 record
        return [payload]

    return []


def _infer_category_from_filename(filename: str) -> str:
    base = os.path.basename(filename)
    name = os.path.splitext(base)[0]
    # contoh: "pembayaran_refund.json" -> "pembayaran_refund"
    return name.lower().strip()


def load_faq_json_file(path: str, default_category: Optional[str] = None) -> List[FAQRecord]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    items = _extract_items(payload)
    if not items:
        log.warning(f"No items found in {path}")
        return []

    category_fallback = (default_category or _infer_category_from_filename(path)).strip() or "general"
    out: List[FAQRecord] = []

    for i, it in enumerate(items):
        # try best-effort mapping common field names
        rid = safe_str(it.get("id") or it.get("_id") or it.get("faq_id") or f"{category_fallback}-{i}")
        category = safe_str(it.get("category") or category_fallback) or "general"
        sub_category = safe_str(it.get("sub_category") or it.get("subcategory") or it.get("subCategory") or "general")

        question = safe_str(it.get("question") or it.get("q") or it.get("prompt") or it.get("instruction"))
        answer = safe_str(it.get("answer") or it.get("a") or it.get("response") or it.get("output"))

        # skip garbage
        if not question.strip() or not answer.strip():
            continue

        out.append(
            FAQRecord(
                id=rid,
                category=category.strip().lower(),
                sub_category=sub_category.strip().lower(),
                question=question.strip(),
                answer=answer.strip(),
                raw_source=os.path.basename(path),
            )
        )

    return out


def load_all_faqs(raw_dir: str) -> List[FAQRecord]:
    paths = []
    for fn in os.listdir(raw_dir):
        if fn.lower().endswith(".json"):
            paths.append(os.path.join(raw_dir, fn))

    paths.sort()
    all_records: List[FAQRecord] = []
    for p in paths:
        recs = load_faq_json_file(p)
        all_records.extend(recs)

    log.info(f"Loaded {len(all_records)} FAQ records from {len(paths)} file(s).")
    return all_records