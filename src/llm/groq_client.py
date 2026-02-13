from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from src.config import settings
from src.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class GroqResponse:
    content: str
    raw: Dict[str, Any]


class GroqAPIError(Exception):
    pass


class GroqClient:
    """
    Minimal Groq Chat Completions wrapper with:
    - retry (exponential backoff + jitter)
    - simple rate limiting (min interval between requests)
    - response normalization (return assistant content)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_sec: int = 30,
        max_retries: int = 3,
        min_interval_sec=0.5,
    ):
        self.api_key = api_key or settings.groq_api_key
        self.model = model or settings.groq_model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.min_interval_sec = min_interval_sec

        self._last_call_ts = 0.0

        if not self.api_key:
            raise GroqAPIError("GROQ_API_KEY is missing. Set it in .env")

    def _sleep_rate_limit(self) -> None:
        now = time.time()
        elapsed = now - self._last_call_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call_ts = time.time()

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        top_p: float = 1.0,
    ) -> GroqResponse:
        """
        messages format:
        [{"role":"system","content":"..."}, {"role":"user","content":"..."}]
        """
        self._sleep_rate_limit()

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
        }

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                if r.status_code == 200:
                    data = r.json()
                    content = (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    return GroqResponse(content=(content or "").strip(), raw=data)

                # Retryable statuses
                if r.status_code in (408, 429, 500, 502, 503, 504):
                    raise GroqAPIError(f"Retryable HTTP {r.status_code}: {r.text[:200]}")
                raise GroqAPIError(f"HTTP {r.status_code}: {r.text[:200]}")

            except (requests.RequestException, GroqAPIError) as e:
                last_err = e
                if attempt >= self.max_retries:
                    break
                # exponential backoff + jitter
                backoff = min(8.0, (2 ** (attempt - 1)) * 0.5)
                jitter = random.uniform(0.0, 0.25)
                sleep_s = backoff + jitter
                log.warning(f"Groq call failed (attempt {attempt}/{self.max_retries}): {e}. Sleeping {sleep_s:.2f}s")
                time.sleep(sleep_s)

        raise GroqAPIError(f"Groq call failed after {self.max_retries} retries: {last_err}")