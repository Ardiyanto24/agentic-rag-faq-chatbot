from __future__ import annotations

import json
import os
import tempfile

import pytest

from src.data_processing.loader import load_faq_json_file
from src.data_processing.preprocessesor import prepare_docs
from src.data_processing.indexer import IndexBuilder


@pytest.fixture()
def tmp_json_file():
    payload = [
        {"id": "1", "category": "pembayaran", "sub_category": "refund", "question": "Apa itu refund?", "answer": "Refund adalah pengembalian dana."},
        {"id": "2", "category": "pembayaran", "sub_category": "refund", "question": "Berapa lama refund?", "answer": "3-5 hari kerja."},
    ]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "faq.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        yield path


def test_loader_reads_records(tmp_json_file):
    recs = load_faq_json_file(tmp_json_file)
    assert len(recs) == 2
    assert recs[0].category == "pembayaran"
    assert recs[0].sub_category == "refund"
    assert recs[0].question.strip() != ""
    assert recs[0].answer.strip() != ""


def test_preprocessor_prepare_docs(tmp_json_file):
    recs = load_faq_json_file(tmp_json_file)
    docs = prepare_docs(recs)
    assert len(docs) == 2
    assert docs[0].text.startswith("PERTANYAAN:")
    assert "JAWABAN:" in docs[0].text
    assert docs[0].metadata["category"] == "pembayaran"


def test_indexer_builds_bm25(tmp_json_file):
    recs = load_faq_json_file(tmp_json_file)
    docs = prepare_docs(recs)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as chroma_dir, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as bm25_dir:
        builder = IndexBuilder(chroma_dir=chroma_dir, bm25_dir=bm25_dir)
        summary = builder.build_all(docs)

        assert "pembayaran" in summary
        assert os.path.exists(summary["pembayaran"]["bm25_path"])
        # chroma persistent dir should exist
        assert os.path.isdir(chroma_dir)