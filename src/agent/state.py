from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal

from src.retrieval.vector_search import RetrievedDoc


Grade = Literal["YES", "NO"]


@dataclass
class AgentState:
    original_question: str
    question: str

    sub_queries: List[str] = field(default_factory=list)

    # retrieval routing
    category: Optional[str] = None
    category_conf: float = 0.0

    # documents
    retrieved_docs: List[RetrievedDoc] = field(default_factory=list)
    reranked_docs: List[RetrievedDoc] = field(default_factory=list)

    # decision
    hallucination_grade: Optional[Grade] = None
    retry_count: int = 0

    # final
    final_response: str = ""

    # metrics / debug
    metrics: Dict[str, float] = field(default_factory=dict)