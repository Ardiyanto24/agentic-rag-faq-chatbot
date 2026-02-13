from __future__ import annotations

from typing import Literal
from src.agent.state import AgentState

Route = Literal["generate", "rewrite", "fallback"]


def route_after_grader(state: AgentState) -> Route:
    """
    Conditional routing setelah Node D (Grader)

    - Jika YES: konteks cukup -> langsung generate
    - Jika NO dan retry_count < 3: rewrite query -> loop
    - Jika NO dan retry_count >= 3: fallback -> stop
    """
    if state.hallucination_grade == "YES":
        return "generate"
    elif state.retry_count < 3:
        return "rewrite"
    else:
        return "fallback"