from __future__ import annotations

import time
from typing import Callable, List

from src.agent.state import AgentState
from src.llm.groq_client import GroqClient
from src.llm import prompts, parsers


class DecomposerNode:
    def __init__(self, llm: GroqClient):
        self.llm = llm

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()

        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": prompts.SYSTEM_DECOMPOSER},
                {"role": "user", "content": prompts.decomposer_user_prompt(state.question)},
            ],
            temperature=0.0,
            max_tokens=256,
        )

        try:
            sub_q = parsers.parse_sub_queries(resp.content, max_n=4)
            state.sub_queries = sub_q if sub_q else [state.question]
        except Exception:
            state.sub_queries = [state.question]

        state.metrics["node_a_decomposer_sec"] = time.perf_counter() - t0
        return state