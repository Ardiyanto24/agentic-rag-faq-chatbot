from __future__ import annotations

import time
from typing import List, Tuple
import random

from src.config import settings
from src.data_processing.loader import load_all_faqs
from src.data_processing.preprocessesor import prepare_docs
from src.retrieval.vector_search import ChromaVectorSearch
from src.retrieval.keyword_search import BM25KeywordSearch
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.classifier import CategoryClassifier
from src.utils.logger import get_logger

log = get_logger(__name__)


def recall_at_k(hits: List[bool], k: int) -> float:
    return sum(1 for h in hits if h) / max(1, len(hits))


def main(sample_n: int = 50, top_k: int = 10) -> None:
    # Load docs (from raw JSON) just for benchmarking queries/ground-truth.
    records = load_all_faqs(settings.data_raw_dir)
    docs = prepare_docs(records)

    if len(docs) == 0:
        raise RuntimeError("No docs loaded. Put your FAQ JSON in data/raw first.")

    random.seed(42)
    eval_docs = random.sample(docs, k=min(sample_n, len(docs)))

    vector = ChromaVectorSearch()
    bm25 = BM25KeywordSearch()
    hybrid = HybridRetriever(vector=vector, keyword=bm25)
    clf = CategoryClassifier(bm25=bm25)

    # Metrics trackers
    hits_vec, hits_bm25, hits_hyb = [], [], []
    lat_vec, lat_bm25, lat_hyb, lat_clf = [], [], [], []

    for d in eval_docs:
        q = d.metadata.get("question", "")
        gt_id = d.doc_id

        # classify (optional in benchmark; we measure it separately)
        t0 = time.perf_counter()
        cat, conf = clf.predict(q)
        lat_clf.append(time.perf_counter() - t0)

        # Vector
        t0 = time.perf_counter()
        res_v = vector.search(query=q, category=cat, top_k=top_k)
        lat_vec.append(time.perf_counter() - t0)
        hits_vec.append(any(r.doc_id == gt_id for r in res_v))

        # BM25
        t0 = time.perf_counter()
        res_b = bm25.search(query=q, category=cat, top_k=top_k)
        lat_bm25.append(time.perf_counter() - t0)
        hits_bm25.append(any(r.doc_id == gt_id for r in res_b))

        # Hybrid
        t0 = time.perf_counter()
        res_h = hybrid.search(query=q, category=cat, top_k=top_k)
        lat_hyb.append(time.perf_counter() - t0)
        hits_hyb.append(any(r.doc_id == gt_id for r in res_h))

    # aggregate
    r_vec = recall_at_k(hits_vec, top_k)
    r_bm25 = recall_at_k(hits_bm25, top_k)
    r_hyb = recall_at_k(hits_hyb, top_k)

    def avg(xs: List[float]) -> float:
        return sum(xs) / max(1, len(xs))

    log.info("=== RETRIEVAL BENCHMARK ===")
    log.info(f"Eval samples: {len(eval_docs)} | top_k={top_k}")
    log.info(f"Recall@{top_k} Vector : {r_vec:.3f}")
    log.info(f"Recall@{top_k} BM25   : {r_bm25:.3f}")
    log.info(f"Recall@{top_k} Hybrid : {r_hyb:.3f}")

    log.info("--- Latency (avg seconds) ---")
    log.info(f"Classifier: {avg(lat_clf):.4f}")
    log.info(f"Vector    : {avg(lat_vec):.4f}")
    log.info(f"BM25      : {avg(lat_bm25):.4f}")
    log.info(f"Hybrid    : {avg(lat_hyb):.4f}")

    # target check
    if avg(lat_hyb) > 0.8:
        log.warning("Hybrid latency > 0.8s target. Consider caching/warmup/reducing top_k or optimizing embedder.")
    else:
        log.info("Hybrid latency meets <0.8s target (avg).")


if __name__ == "__main__":
    # You can edit sample_n/top_k here quickly
    main(sample_n=50, top_k=10)