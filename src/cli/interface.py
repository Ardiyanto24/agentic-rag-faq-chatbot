from __future__ import annotations

import argparse
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Dict

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.status import Status

from src.agent.state import AgentState
from src.agent.workflow import build_workflow

from src.llm.groq_client import GroqClient, RateLimitExceeded

from src.retrieval.vector_search import ChromaVectorSearch
from src.retrieval.keyword_search import BM25KeywordSearch
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.classifier import CategoryClassifier

from src.agent.nodes.decomposer import DecomposerNode
from src.agent.nodes.retriever import RetrieverNode
from src.agent.nodes.reranker import RerankerNode
from src.agent.nodes.grader import GraderNode
from src.agent.nodes.generator import GeneratorNode
from src.agent.nodes.rewriter import RewriterNode
from src.agent.nodes.fallback import FallbackNode


console = Console()


def _sget(obj: Any, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    return {"_raw": repr(obj)}


def invoke_with_one_retry(graph, state: AgentState):
    try:
        return graph.invoke(state)
    except RateLimitExceeded as e:
        wait_sec = getattr(e, "retry_after_sec", 30)
        console.print(
            f"\n⏳ [yellow]Kami sedang menerima banyak permintaan. "
            f"Menunggu {wait_sec}s lalu mencoba lagi...[/yellow]"
        )
        time.sleep(wait_sec)

        # retry sekali
        try:
            return graph.invoke(state)
        except RateLimitExceeded:
            console.print("\n❗ [red]Maaf, sistem sedang sangat sibuk.[/red]")
            console.print("Silakan tunggu sebentar dan coba lagi.")
            return None


def make_graph():
    llm = GroqClient(min_interval_sec=0.6)

    vector = ChromaVectorSearch()
    bm25 = BM25KeywordSearch()
    hybrid = HybridRetriever(vector=vector, keyword=bm25)
    clf = CategoryClassifier(bm25=bm25)

    node_a = DecomposerNode(llm)
    node_b = RetrieverNode(retriever=hybrid, classifier=clf, top_k=10)
    node_c = RerankerNode(llm, top_k_in=10, threshold=6.0, top_k_out=3)
    node_d = GraderNode(llm)
    node_e = GeneratorNode(llm, max_tokens=256)
    node_f = RewriterNode(llm)
    node_g = FallbackNode()

    return build_workflow(node_a, node_b, node_c, node_d, node_e, node_f, node_g)


def run_once(graph, question: str, debug: bool = False):
    question = (question or "").strip()
    if not question:
        console.print("[red]Pertanyaan kosong.[/red]")
        return

    state = AgentState(original_question=question, question=question)

    t0 = time.perf_counter()

    with Status("⚙️  Processing...", console=console, spinner="dots"):
        out = invoke_with_one_retry(graph, state)

    if out is None:
        return

    elapsed = time.perf_counter() - t0

    console.print("\n📝 [bold]Answer:[/bold]")
    console.print(Panel(_sget(out, "final_response", ""), title="Response", expand=False))
    console.print(f"⏱️  Response time: {elapsed:.2f}s")

    if debug:
        d = _to_dict(out)
        d["retrieved_docs"] = f"{len(_sget(out, 'retrieved_docs', []) or [])} docs"
        d["reranked_docs"] = f"{len(_sget(out, 'reranked_docs', []) or [])} docs"
        console.print("\n🐛 [bold]Debug State:[/bold]")
        console.print(d)


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG FAQ Chatbot (CLI)")
    parser.add_argument("-q", "--question", type=str, default="")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    header = Panel.fit(
        Text("Agentic RAG FAQ Chatbot v1.0\nTech Company Customer Support", justify="center"),
        border_style="cyan",
    )
    console.print(header)

    graph = make_graph()

    if args.question:
        run_once(graph, args.question, debug=args.debug)
        return

    while True:
        console.print("\n💬 Ask a question (or 'exit' to quit):")
        q = console.input("> ").strip()
        if q.lower() in {"exit", "quit"}:
            console.print("Bye 👋")
            break
        run_once(graph, q, debug=args.debug)