from __future__ import annotations

import time

from src.agent.state import AgentState
from src.llm.groq_client import GroqClient
from src.llm import prompts
from src.agent.nodes.grader import build_context


class GeneratorNode:
    def __init__(self, llm: GroqClient, max_tokens: int = 256):
        self.llm = llm
        self.max_tokens = max_tokens

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()

        context = build_context(state.reranked_docs)

        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": prompts.SYSTEM_GENERATOR},
                {"role": "user", "content": prompts.generator_user_prompt(state.question, context)},
            ],
            temperature=0.0,
            max_tokens=self.max_tokens,
        )

        state.final_response = resp.content
        state.metrics["node_e_generator_sec"] = time.perf_counter() - t0
        return state