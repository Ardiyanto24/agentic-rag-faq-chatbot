from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.retrieval.vector_search import ChromaVectorSearch, RetrievedDoc
from src.retrieval.keyword_search import BM25KeywordSearch


def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievedDoc]],
    k: int = 60,
    top_k: int = 10,
) -> List[RetrievedDoc]:
    """
    ranked_lists: list of ranked doc lists (best first)
    Output: fused ranking by RRF score
    """
    scores: Dict[str, float] = {}
    chosen: Dict[str, RetrievedDoc] = {}

    for lst in ranked_lists:
        for rank, doc in enumerate(lst, start=1):
            scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + 1.0 / (k + rank)
            # simpan representative doc object (metadata/text)
            if doc.doc_id not in chosen:
                chosen[doc.doc_id] = doc

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    out: List[RetrievedDoc] = []
    for doc_id, sc in fused:
        base = chosen[doc_id]
        out.append(
            RetrievedDoc(
                doc_id=base.doc_id,
                text=base.text,
                metadata=base.metadata,
                score=float(sc),
                source="hybrid",
            )
        )
    return out


@dataclass
class HybridRetriever:
    vector: ChromaVectorSearch
    keyword: BM25KeywordSearch

    def search(self, query: str, category: str, top_k: int = 10, k_rrf: int = 60) -> List[RetrievedDoc]:
        v = self.vector.search(query=query, category=category, top_k=top_k)
        b = self.keyword.search(query=query, category=category, top_k=top_k)
        fused = reciprocal_rank_fusion([v, b], k=k_rrf, top_k=top_k)
        return fused