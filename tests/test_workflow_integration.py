from __future__ import annotations

from src.agent.state import AgentState
from src.agent.workflow import build_workflow

def sget(out, key: str):
    return out[key] if isinstance(out, dict) else getattr(out, key)


class FakeNode:
    """
    Node wrapper untuk integration test:
    - deterministic
    - no external I/O
    """
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, state: AgentState) -> AgentState:
        return self.fn(state)


def test_workflow_yes_goes_to_generate():
    # Node A: set sub_queries
    node_a = FakeNode(lambda s: (s.sub_queries.clear() or s.sub_queries.append(s.question) or s))

    # Node B/C: no-op
    node_b = FakeNode(lambda s: s)
    node_c = FakeNode(lambda s: s)

    # Node D: YES
    node_d = FakeNode(lambda s: (setattr(s, "hallucination_grade", "YES") or s))

    # Node E: generate
    node_e = FakeNode(lambda s: (setattr(s, "final_response", "OK") or s))

    # Node F: rewrite (should not run)
    node_f = FakeNode(lambda s: (setattr(s, "retry_count", s.retry_count + 1) or s))

    # Node G: fallback
    node_g = FakeNode(lambda s: (setattr(s, "final_response", "FB") or s))

    graph = build_workflow(node_a, node_b, node_c, node_d, node_e, node_f, node_g)

    q = "test"
    out = graph.invoke(AgentState(original_question=q, question=q))

    assert sget(out, "final_response") == "OK"
    assert sget(out, "retry_count") == 0


def test_workflow_no_loops_then_fallback_after_3():
    # Node A: refresh sub_queries based on updated question
    node_a = FakeNode(lambda s: (s.sub_queries.clear() or s.sub_queries.append(s.question) or s))
    node_b = FakeNode(lambda s: s)
    node_c = FakeNode(lambda s: s)

    # Node D: always NO
    node_d = FakeNode(lambda s: (setattr(s, "hallucination_grade", "NO") or s))

    # Node E: generate (should never run)
    node_e = FakeNode(lambda s: (setattr(s, "final_response", "OK") or s))

    # Node F: rewrite increments retry and changes question
    def rewrite(s: AgentState) -> AgentState:
        s.retry_count += 1
        s.question = f"{s.question} (rewritten)"
        return s

    node_f = FakeNode(rewrite)

    # Node G: fallback
    node_g = FakeNode(lambda s: (setattr(s, "final_response", "FB") or s))

    graph = build_workflow(node_a, node_b, node_c, node_d, node_e, node_f, node_g)

    q = "x"
    out = graph.invoke(AgentState(original_question=q, question=q))

    assert sget(out, "final_response") == "FB"
    assert sget(out, "retry_count") == 3