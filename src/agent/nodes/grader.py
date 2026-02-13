from __future__ import annotations

import time
from typing import List

from src.agent.state import AgentState
from src.llm.groq_client import GroqClient
from src.llm import prompts, parsers


def build_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        parts.append(f"[DOC {i}] {d.text}")
    return "\n\n".join(parts).strip()


class GraderNode:
    def __init__(self, llm: GroqClient):
        self.llm = llm

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()

        if not (state.reranked_docs or []):
            state.hallucination_grade = "NO"
            state.metrics["node_d_grader_sec"] = time.perf_counter() - t0
            state.metrics["node_d_grader_note"] = "no_reranked_docs"
            return state

        context = build_context(state.reranked_docs)

        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": prompts.SYSTEM_GRADER},
                {"role": "user", "content": prompts.grader_user_prompt(state.question, context)},
            ],
            temperature=0.0,
            max_tokens=8,
        )

        state.hallucination_grade = parsers.parse_yes_no(resp.content)
        state.metrics["node_d_grader_sec"] = time.perf_counter() - t0
        return state