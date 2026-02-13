from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple

from src.llm.groq_client import GroqClient
from src.llm import prompts
from src.llm import parsers


@dataclass
class PromptEvalResult:
    name: str
    ok: bool
    detail: str


def eval_grader(client: GroqClient, question: str, context: str) -> PromptEvalResult:
    resp = client.chat(
        messages=[
            {"role": "system", "content": prompts.SYSTEM_GRADER},
            {"role": "user", "content": prompts.grader_user_prompt(question, context)},
        ],
        temperature=0.0,
        max_tokens=8,
    )
    try:
        yn = parsers.parse_yes_no(resp.content)
        return PromptEvalResult("grader", True, yn)
    except Exception as e:
        return PromptEvalResult("grader", False, f"parse error: {e} | raw={resp.content!r}")


def eval_decomposer(client: GroqClient, question: str) -> PromptEvalResult:
    resp = client.chat(
        messages=[
            {"role": "system", "content": prompts.SYSTEM_DECOMPOSER},
            {"role": "user", "content": prompts.decomposer_user_prompt(question)},
        ],
        temperature=0.0,
        max_tokens=256,
    )
    try:
        sq = parsers.parse_sub_queries(resp.content)
        return PromptEvalResult("decomposer", True, f"{sq}")
    except Exception as e:
        return PromptEvalResult("decomposer", False, f"parse error: {e} | raw={resp.content!r}")


def eval_rewriter(client: GroqClient, question: str) -> PromptEvalResult:
    resp = client.chat(
        messages=[
            {"role": "system", "content": prompts.SYSTEM_REWRITER},
            {"role": "user", "content": prompts.rewriter_user_prompt(question)},
        ],
        temperature=0.0,
        max_tokens=128,
    )
    try:
        rw = parsers.parse_rewrites(resp.content)
        return PromptEvalResult("rewriter", True, f"{rw}")
    except Exception as e:
        return PromptEvalResult("rewriter", False, f"parse error: {e} | raw={resp.content!r}")


def eval_generator(client: GroqClient, question: str, context: str) -> PromptEvalResult:
    resp = client.chat(
        messages=[
            {"role": "system", "content": prompts.SYSTEM_GENERATOR},
            {"role": "user", "content": prompts.generator_user_prompt(question, context)},
        ],
        temperature=0.0,
        max_tokens=256,
    )
    # Heuristic hallucination check: if context empty, answer must say "tidak tersedia"
    if not context.strip() and "tidak tersedia" not in resp.content.lower():
        return PromptEvalResult("generator", False, f"possible hallucination | {resp.content}")
    return PromptEvalResult("generator", True, resp.content)


def eval_reranker(client: GroqClient, query: str, docs: List[Dict[str, str]]) -> PromptEvalResult:
    resp = client.chat(
        messages=[
            {"role": "system", "content": prompts.SYSTEM_RERANKER},
            {"role": "user", "content": prompts.reranker_user_prompt(query, docs)},
        ],
        temperature=0.0,
        max_tokens=256,
    )
    try:
        scores = parsers.parse_rerank_scores(resp.content)
        return PromptEvalResult("reranker", True, f"{scores[:5]}")
    except Exception as e:
        return PromptEvalResult("reranker", False, f"parse error: {e} | raw={resp.content!r}")