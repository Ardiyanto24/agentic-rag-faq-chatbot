from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # env
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama3-8b-8192")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

    # paths
    data_raw_dir: str = os.getenv("DATA_RAW_DIR", "data/raw")
    chroma_dir: str = os.getenv("CHROMA_DIR", "vector_stores/chromadb")
    bm25_dir: str = os.getenv("BM25_DIR", "vector_stores/bm25_indexes")

    # indexing defaults
    chroma_collection_prefix: str = "faq"
    top_k_chroma: int = 10
    top_k_bm25: int = 10


settings = Settings()