from __future__ import annotations

import time

from src.agent.state import AgentState
from src.llm.groq_client import GroqClient
from src.llm import prompts, parsers


class RewriterNode:
    def __init__(self, llm: GroqClient):
        self.llm = llm

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()

        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": prompts.SYSTEM_REWRITER},
                {"role": "user", "content": prompts.rewriter_user_prompt(state.question)},
            ],
            temperature=0.0,
            max_tokens=128,
        )

        rewrites = parsers.parse_rewrites(resp.content, max_n=2)
        if rewrites:
            state.question = rewrites[0]

        state.retry_count += 1
        state.metrics["node_f_rewriter_sec"] = time.perf_counter() - t0
        return state