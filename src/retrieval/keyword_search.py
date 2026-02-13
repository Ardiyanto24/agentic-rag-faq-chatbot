from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.config import settings
from src.utils.logger import get_logger
from src.utils.textnorm import sanitize_key
from src.retrieval.vector_search import RetrievedDoc, sanitize_category

log = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
    # baseline tokenizer, nanti bisa ditingkatkan (stopwords/stemming)
    return [t for t in re.findall(r"[A-Za-z0-9_]+", (text or "").lower()) if t]


@dataclass
class BM25Bundle:
    bm25: object
    doc_ids: List[str]
    corpus: List[str]
    metadatas: List[Dict[str, str]]


class BM25KeywordSearch:
    def __init__(self, bm25_dir: Optional[str] = None):
        self.bm25_dir = bm25_dir or settings.bm25_dir
        self._cache: Dict[str, BM25Bundle] = {}

    def _bundle_path(self, category: str) -> str:
        return os.path.join(self.bm25_dir, f"{sanitize_key(category)}.pkl")

    def load_category(self, category: str) -> Optional[BM25Bundle]:
        safe = sanitize_category(category)
        if safe in self._cache:
            return self._cache[safe]

        path = self._bundle_path(category)
        if not os.path.exists(path):
            log.warning(f"BM25 index not found for category='{category}' path='{path}'")
            return None

        with open(path, "rb") as f:
            bundle = pickle.load(f)

        # bundle bisa berupa BM25Bundle dataclass dari Phase 1.
        # Kita normalisasi supaya field yang kita pakai pasti ada.
        norm = BM25Bundle(
            bm25=bundle.bm25,
            doc_ids=bundle.doc_ids,
            corpus=bundle.corpus,
            metadatas=bundle.metadatas,
        )

        self._cache[safe] = norm
        return norm

    def available_categories(self) -> List[str]:
        # list pkl files in bm25_dir
        if not os.path.isdir(self.bm25_dir):
            return []
        cats = []
        for fn in os.listdir(self.bm25_dir):
            if fn.endswith(".pkl"):
                cats.append(fn[:-4])  # already sanitized
        return sorted(set(cats))

    def search(self, query: str, category: str, top_k: int = 10) -> List[RetrievedDoc]:
        bundle = self.load_category(category)
        if bundle is None:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = bundle.bm25.get_scores(tokens)  # numpy array-like
        # ambil top_k index
        ranked = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]

        out: List[RetrievedDoc] = []
        for i in ranked:
            out.append(
                RetrievedDoc(
                    doc_id=str(bundle.doc_ids[i]),
                    text=str(bundle.corpus[i]),
                    metadata=bundle.metadatas[i] or {},
                    score=float(scores[i]),
                    source="bm25",
                )
            )
        return out