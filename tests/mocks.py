from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class MockResp:
    content: str
    raw: Dict[str, Any] = None


class MockGroqClient:
    def __init__(self, scripted: List[str]):
        self.scripted = scripted
        self.calls = 0

    def chat(self, *args, **kwargs) -> MockResp:
        if self.calls >= len(self.scripted):
            return MockResp(content="")
        out = self.scripted[self.calls]
        self.calls += 1
        return MockResp(content=out, raw={})