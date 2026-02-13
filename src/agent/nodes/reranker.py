from __future__ import annotations

import time
from typing import Dict, List

from src.agent.state import AgentState
from src.llm import prompts, parsers
from src.llm.groq_client import GroqAPIError
from src.llm.parsers import ParseError
from src.retrieval.vector_search import RetrievedDoc


class RerankerNode:
    def __init__(self, llm, top_k_in: int = 10, threshold: float = 6.0, top_k_out: int = 3):
        self.llm = llm
        self.top_k_in = top_k_in
        self.threshold = threshold
        self.top_k_out = top_k_out

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()

        cand = (state.retrieved_docs or [])[: self.top_k_in]
        if not cand:
            state.reranked_docs = []
            state.metrics["node_c_reranker_note"] = "no_candidates"
            state.metrics["node_c_reranker_sec"] = time.perf_counter() - t0
            state.metrics["node_c_reranked_n"] = 0.0
            return state

        docs_payload = [{"doc_id": d.doc_id, "text": d.text} for d in cand]

        try:
            resp = self.llm.chat(
                messages=[
                    {"role": "system", "content": prompts.SYSTEM_RERANKER},
                    {"role": "user", "content": prompts.reranker_user_prompt(state.question, docs_payload)},
                ],
                temperature=0.0,
                max_tokens=256,
            )
            scores = parsers.parse_rerank_scores(resp.content)
            score_map: Dict[str, float] = {doc_id: float(s) for doc_id, s in scores}

        except (ParseError, GroqAPIError, Exception) as e:
            # FAIL-SAFE: jangan crash, anggap rerank gagal
            state.reranked_docs = []
            state.metrics["node_c_reranker_error"] = type(e).__name__
            state.metrics["node_c_reranker_note"] = "rerank_failed_fallback_empty"
            state.metrics["node_c_reranker_sec"] = time.perf_counter() - t0
            state.metrics["node_c_reranked_n"] = 0.0
            return state

        reranked: List[RetrievedDoc] = []
        for d in cand:
            s = score_map.get(d.doc_id, 0.0)
            if s >= self.threshold:
                reranked.append(
                    RetrievedDoc(
                        doc_id=d.doc_id,
                        text=d.text,
                        metadata=d.metadata,
                        score=float(s),
                        source="reranked",
                    )
                )

        reranked.sort(key=lambda x: x.score, reverse=True)
        state.reranked_docs = reranked[: self.top_k_out]

        state.metrics["node_c_reranker_sec"] = time.perf_counter() - t0
        state.metrics["node_c_reranked_n"] = float(len(state.reranked_docs))
        return state