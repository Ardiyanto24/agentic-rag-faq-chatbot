from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple
import re

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.data_processing.preprocessesor import PreparedDoc
from src.utils.logger import get_logger
from src.utils.textnorm import sanitize_key

log = get_logger(__name__)


def _tokenize_for_bm25(text: str) -> List[str]:
    # simple tokenization (BM25 baseline)
    # nanti Phase 2 bisa dituning (stopwords, stemming, dll)
    return [t for t in text.lower().split() if t]


@dataclass
class BM25Bundle:
    bm25: BM25Okapi
    doc_ids: List[str]
    corpus: List[str]
    metadatas: List[Dict[str, str]]


class IndexBuilder:
    def __init__(self, chroma_dir: str | None = None, bm25_dir: str | None = None):
        self.chroma_dir = chroma_dir or settings.chroma_dir
        self.bm25_dir = bm25_dir or settings.bm25_dir

        os.makedirs(self.chroma_dir, exist_ok=True)
        os.makedirs(self.bm25_dir, exist_ok=True)

        self.embedder = SentenceTransformer(settings.embedding_model)

        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def _collection_name(self, category: str) -> str:
        return f"{settings.chroma_collection_prefix}__{sanitize_key(category)}"

    def build_chroma_for_category(self, docs: List[PreparedDoc], category: str) -> str:
        cname = self._collection_name(category)

        # recreate collection (Phase 1: full rebuild)
        try:
            self.chroma_client.delete_collection(cname)
        except Exception:
            pass

        col = self.chroma_client.create_collection(name=cname)

        texts = [d.text for d in docs]
        ids = [d.doc_id for d in docs]
        metadatas = [d.metadata for d in docs]

        # embed all
        # multilingual-e5 biasanya bagus pakai prefix "query:"/"passage:".
        # Untuk dokumen, kita bisa pakai "passage:".
        emb = self.embedder.encode([f"passage: {t}" for t in texts], normalize_embeddings=True).tolist()

        col.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=emb)
        log.info(f"Chroma indexed: category='{category}' docs={len(docs)} collection='{cname}'")
        return cname

    def build_bm25_for_category(self, docs: List[PreparedDoc], category: str) -> str:
        corpus = [d.text for d in docs]
        tokenized = [_tokenize_for_bm25(t) for t in corpus]
        bm25 = BM25Okapi(tokenized)

        bundle = BM25Bundle(
            bm25=bm25,
            doc_ids=[d.doc_id for d in docs],
            corpus=corpus,
            metadatas=[d.metadata for d in docs],
        )

        out_path = os.path.join(self.bm25_dir, f"{sanitize_key(category)}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(bundle, f)

        log.info(f"BM25 indexed: category='{category}' docs={len(docs)} file='{out_path}'")
        return out_path

    def build_all(self, docs: List[PreparedDoc]) -> Dict[str, Dict[str, str]]:
        # group per category
        by_cat: Dict[str, List[PreparedDoc]] = {}
        for d in docs:
            by_cat.setdefault(d.category, []).append(d)

        summary: Dict[str, Dict[str, str]] = {}
        for cat, items in sorted(by_cat.items(), key=lambda x: x[0]):
            chroma_name = self.build_chroma_for_category(items, cat)
            bm25_path = self.build_bm25_for_category(items, cat)
            summary[cat] = {"chroma_collection": chroma_name, "bm25_path": bm25_path}

        return summary