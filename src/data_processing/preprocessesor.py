from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from src.data_processing.loader import FAQRecord


_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text).strip()
    return text


@dataclass
class PreparedDoc:
    doc_id: str
    category: str
    sub_category: str
    text: str
    metadata: Dict[str, str]


def prepare_docs(records: List[FAQRecord]) -> List[PreparedDoc]:
    docs: List[PreparedDoc] = []
    for r in records:
        q = normalize_text(r.question)
        a = normalize_text(r.answer)

        # format konsisten untuk retrieval
        text = f"PERTANYAAN: {q}\nJAWABAN: {a}"

        md = {
            "id": r.id,
            "category": r.category,
            "sub_category": r.sub_category,
            "question": q,
            "answer": a,
            "source": r.raw_source,
        }
        docs.append(
            PreparedDoc(
                doc_id=r.id,
                category=r.category,
                sub_category=r.sub_category,
                text=text,
                metadata=md,
            )
        )
    return docs