from __future__ import annotations

import random

from src.config import settings
from src.data_processing.loader import load_all_faqs
from src.data_processing.preprocessesor import prepare_docs
from src.llm.groq_client import GroqClient
from src.llm.eval import (
    eval_decomposer,
    eval_grader,
    eval_generator,
    eval_reranker,
    eval_rewriter,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


def main(n: int = 5) -> None:
    records = load_all_faqs(settings.data_raw_dir)
    docs = prepare_docs(records)
    if not docs:
        raise RuntimeError("No docs found. Put FAQ JSON in data/raw.")

    random.seed(42)
    samples = random.sample(docs, k=min(n, len(docs)))

    client = GroqClient()

    for d in samples:
        q = d.metadata.get("question", "")
        # context: gunakan 1 dokumen ground-truth sebagai context minimal
        context = d.text

        log.info("====================================")
        log.info(f"QUESTION: {q}")

        r1 = eval_decomposer(client, q)
        log.info(f"[decomposer] ok={r1.ok} | {r1.detail}")

        r2 = eval_rewriter(client, q)
        log.info(f"[rewriter] ok={r2.ok} | {r2.detail}")

        # reranker pakai 2 docs contoh (1 benar, 1 random)
        distractor = random.choice(docs).text
        rerank_docs = [
            {"doc_id": d.doc_id, "text": d.text},
            {"doc_id": "distractor", "text": distractor},
        ]
        r3 = eval_reranker(client, q, rerank_docs)
        log.info(f"[reranker] ok={r3.ok} | {r3.detail}")

        r4 = eval_grader(client, q, context)
        log.info(f"[grader] ok={r4.ok} | {r4.detail}")

        r5 = eval_generator(client, q, context)
        log.info(f"[generator] ok={r5.ok} | {r5.detail[:200]}")

    log.info("DONE.")


if __name__ == "__main__":
    main(n=5)