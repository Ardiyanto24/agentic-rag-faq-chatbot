from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.retrieval.keyword_search import BM25KeywordSearch


@dataclass
class CategoryClassifier:
    bm25: BM25KeywordSearch
    default_category: str = "general"

    def available_categories(self) -> List[str]:
        # BM25 returns sanitized names. For Phase 2, we use sanitized consistently.
        cats = self.bm25.available_categories()
        return cats if cats else [self.default_category]

    def predict(self, query: str, candidates: Optional[List[str]] = None) -> Tuple[str, float]:
        """
        Returns (best_category, confidence_score)
        confidence_score here = best BM25 score (relative measure)
        """
        cats = candidates or self.available_categories()
        if not cats:
            return self.default_category, 0.0
        if len(cats) == 1:
            return cats[0], 1.0

        best_cat = self.default_category
        best_score = float("-inf")

        # Skor cepat: ambil top-1 dari BM25 search per category
        for cat in cats:
            res = self.bm25.search(query=query, category=cat, top_k=1)
            score = res[0].score if res else 0.0
            if score > best_score:
                best_score = score
                best_cat = cat

        # Heuristic confidence normalization (optional)
        conf = float(best_score) if best_score != float("-inf") else 0.0
        return best_cat, conf