from __future__ import annotations

import time
from src.agent.state import AgentState


DEFAULT_FALLBACK = (
    "Maaf, informasi tersebut belum tersedia di FAQ kami saat ini. "
    "Silakan hubungi Customer Support untuk bantuan lebih lanjut."
)


class FallbackNode:
    def __init__(self, message: str = DEFAULT_FALLBACK):
        self.message = message

    def __call__(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        state.final_response = self.message
        state.metrics["node_g_fallback_sec"] = time.perf_counter() - t0
        return state