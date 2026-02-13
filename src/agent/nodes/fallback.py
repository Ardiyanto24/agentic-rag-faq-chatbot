from __future__ import annotations

import time
from src.agent.state import AgentState

DEFAULT_FALLBACK = "Maaf, saya tidak dapat membantu dengan pertanyaan itu."

class FallbackNode:
    def __call__(self, state: AgentState) -> AgentState:
        state.final_response = DEFAULT_FALLBACK
        state.metrics["node_g_fallback"] = 1.0
        return state