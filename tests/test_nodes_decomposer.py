from __future__ import annotations

from src.agent.state import AgentState
from src.agent.nodes.decomposer import DecomposerNode
from tests.mocks import MockGroqClient


def test_decomposer_updates_subqueries():
    llm = MockGroqClient(['{"sub_queries":["q1","q2"]}'])
    node = DecomposerNode(llm=llm)

    state = AgentState(original_question="x", question="x")
    out = node(state)

    assert out.sub_queries == ["q1", "q2"]
    assert "node_a_decomposer_sec" in out.metrics