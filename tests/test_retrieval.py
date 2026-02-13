from __future__ import annotations

import tempfile
import os
import json

from src.data_processing.loader import load_faq_json_file
from src.data_processing.preprocessesor import prepare_docs
from src.data_processing.indexer import IndexBuilder
from src.retrieval.vector_search import ChromaVectorSearch
from src.retrieval.keyword_search import BM25KeywordSearch

import sys
import pytest

import sys
import pytest

if sys.platform.startswith("win"):
    pytest.skip("Skip retrieval smoke on Windows due to Chroma file lock; run manually in WSL/Linux.", allow_module_level=True)


def test_retrieval_smoke():
    payload = [
        {"id": "1", "category": "billing", "sub_category": "refund", "question": "Apa itu refund?", "answer": "Refund adalah pengembalian dana."},
        {"id": "2", "category": "billing", "sub_category": "refund", "question": "Berapa lama refund?", "answer": "3-5 hari kerja."},
    ]

    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "faq.json")
        with open(raw, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

        recs = load_faq_json_file(raw)
        docs = prepare_docs(recs)

        chroma_dir = os.path.join(d, "chroma")
        bm25_dir = os.path.join(d, "bm25")

        builder = IndexBuilder(chroma_dir=chroma_dir, bm25_dir=bm25_dir)
        builder.build_all(docs)

        # now retrieval
        vec = ChromaVectorSearch(chroma_dir=chroma_dir)
        kw = BM25KeywordSearch(bm25_dir=bm25_dir)

        res_v = vec.search("refund itu apa", category="billing", top_k=5)
        res_k = kw.search("refund", category="billing", top_k=5)

        assert len(res_v) > 0
        assert len(res_k) > 0