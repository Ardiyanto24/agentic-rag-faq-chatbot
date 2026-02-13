from __future__ import annotations

from src.agent.state import AgentState
from src.agent.nodes.grader import GraderNode
from src.retrieval.vector_search import RetrievedDoc
from tests.mocks import MockGroqClient


def test_grader_sets_yes_no():
    llm = MockGroqClient(["YES"])
    node = GraderNode(llm=llm)

    state = AgentState(original_question="x", question="x")
    state.reranked_docs = [
        RetrievedDoc(doc_id="1", text="PERTANYAAN: ... JAWABAN: ...", metadata={}, score=1.0, source="hybrid")
    ]

    out = node(state)
    assert out.hallucination_grade == "YES"
    assert "node_d_grader_sec" in out.metrics