from __future__ import annotations

import time
from typing import Dict, List

from src.agent.state import AgentState
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.classifier import CategoryClassifier
from src.retrieval.vector_search import RetrievedDoc


class RetrieverNode:
    def __init__(self, retriever: HybridRetriever, classifier: CategoryClassifier, top_k: int = 10):
        self.retriever = retriever
        self.classifier = classifier
        self.top_k = top_k

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()

        # category prediction (based on current question)
        cat, conf = self.classifier.predict(state.question)
        state.category = cat
        state.category_conf = conf

        merged: Dict[str, RetrievedDoc] = {}

        # for each sub query, retrieve
        queries = state.sub_queries or [state.question]
        for q in queries:
            docs = self.retriever.search(query=q, category=cat, top_k=self.top_k)
            for d in docs:
                # keep best score if doc repeats
                if (d.doc_id not in merged) or (d.score > merged[d.doc_id].score):
                    merged[d.doc_id] = d

        # sort by score desc
        state.retrieved_docs = sorted(merged.values(), key=lambda x: x.score, reverse=True)

        state.metrics["node_b_retriever_sec"] = time.perf_counter() - t0
        state.metrics["node_b_retrieved_n"] = float(len(state.retrieved_docs))
        return state