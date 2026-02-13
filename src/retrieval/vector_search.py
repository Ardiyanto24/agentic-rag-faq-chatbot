from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import re
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.utils.logger import get_logger
from src.utils.textnorm import sanitize_key

log = get_logger(__name__)


@dataclass
class RetrievedDoc:
    doc_id: str
    text: str
    metadata: Dict[str, str]
    score: float
    source: str  # "chroma" | "bm25" | "hybrid"


def sanitize_category(category: str) -> str:
    """
    HARUS konsisten dengan sanitize di Phase 1 indexer.
    Rule Chroma: hanya [a-zA-Z0-9._-], start/end alnum, len 3-512.
    """
    safe = (category or "").strip().lower().replace(" ", "_")
    safe = re.sub(r"[^a-z0-9._-]+", "_", safe)
    safe = re.sub(r"^[^a-z0-9]+", "", safe)
    safe = re.sub(r"[^a-z0-9]+$", "", safe)
    if len(safe) < 3:
        safe = "general"
    return safe


class ChromaVectorSearch:
    def __init__(self, chroma_dir: Optional[str] = None, embedding_model: Optional[str] = None):
        self.chroma_dir = chroma_dir or settings.chroma_dir
        self.embedding_model = embedding_model or settings.embedding_model

        # Load once (cache)
        self.embedder = SentenceTransformer(self.embedding_model)

        self.client = chromadb.PersistentClient(
            path=self.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def _collection_name(self, category: str) -> str:
        return f"{settings.chroma_collection_prefix}__{sanitize_key(category)}"

    def list_categories(self) -> List[str]:
        """
        Mengambil category dari collection names yang ada di Chroma.
        """
        cols = self.client.list_collections()
        prefix = f"{settings.chroma_collection_prefix}__"
        cats = []
        for c in cols:
            name = getattr(c, "name", None) or c["name"]
            if name.startswith(prefix):
                cats.append(name[len(prefix):])
        return sorted(set(cats))

    def search(self, query: str, category: str, top_k: int = 10) -> List[RetrievedDoc]:
        cname = self._collection_name(category)
        try:
            col = self.client.get_collection(name=cname)
        except Exception:
            log.warning(f"Chroma collection not found: {cname}")
            return []

        q_emb = self.embedder.encode([f"query: {query}"], normalize_embeddings=True).tolist()

        res = col.query(
            query_embeddings=q_emb,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # Chroma returns distances (lower better) for some metrics.
        # Kita convert jadi score = -distance agar higher better.
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        mds = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        out: List[RetrievedDoc] = []
        for i in range(len(ids)):
            score = -float(dists[i]) if dists else 0.0
            out.append(
                RetrievedDoc(
                    doc_id=str(ids[i]),
                    text=str(docs[i]),
                    metadata=mds[i] or {},
                    score=score,
                    source="chroma",
                )
            )

        return out