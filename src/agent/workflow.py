from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from src.agent.state import AgentState
from src.agent.edges import route_after_grader

# Import types biar jelas (dependency injection)
from src.agent.nodes.decomposer import DecomposerNode
from src.agent.nodes.retriever import RetrieverNode
from src.agent.nodes.reranker import RerankerNode
from src.agent.nodes.grader import GraderNode
from src.agent.nodes.generator import GeneratorNode
from src.agent.nodes.rewriter import RewriterNode
from src.agent.nodes.fallback import FallbackNode


def build_workflow(
    node_a: DecomposerNode,
    node_b: RetrieverNode,
    node_c: RerankerNode,
    node_d: GraderNode,
    node_e: GeneratorNode,
    node_f: RewriterNode,
    node_g: FallbackNode,
):
    """
    Build + compile LangGraph workflow.
    Node di-inject supaya:
    - production bisa pakai node asli
    - integration test bisa pakai fake node (no network, deterministic)
    """
    g = StateGraph(AgentState)

    # register nodes
    g.add_node("decompose", node_a)
    g.add_node("retrieve", node_b)
    g.add_node("rerank", node_c)
    g.add_node("grade", node_d)
    g.add_node("generate", node_e)
    g.add_node("rewrite", node_f)
    g.add_node("fallback", node_g)

    # linear edges
    g.add_edge(START, "decompose")
    g.add_edge("decompose", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "grade")

    # conditional edge after grader
    g.add_conditional_edges(
        "grade",
        route_after_grader,
        path_map={
            "generate": "generate",
            "rewrite": "rewrite",
            "fallback": "fallback",
        },
    )

    # termination
    g.add_edge("generate", END)
    g.add_edge("fallback", END)

    # loop
    g.add_edge("rewrite", "decompose")

    return g.compile()