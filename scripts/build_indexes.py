from __future__ import annotations

import argparse
import random

from src.config import settings
from src.data_processing.loader import load_all_faqs
from src.data_processing.preprocessesor import prepare_docs
from src.data_processing.indexer import IndexBuilder
from src.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0, help="Build indexes using N random docs (0 = all).")
    args = parser.parse_args()

    records = load_all_faqs(settings.data_raw_dir)
    docs = prepare_docs(records)

    if args.sample and args.sample > 0:
        random.seed(42)
        docs = random.sample(docs, k=min(args.sample, len(docs)))
        log.info(f"Using sample docs: {len(docs)}")

    builder = IndexBuilder()
    summary = builder.build_all(docs)

    log.info("=== INDEX BUILD SUMMARY ===")
    for cat, info in summary.items():
        log.info(f"- {cat}: chroma={info['chroma_collection']} | bm25={info['bm25_path']}")


if __name__ == "__main__":
    main()