"""Ollama-backed target LLM for the utility-evaluation pipeline.

Lets us produce real R_raw / R_san responses without an OpenAI key —
useful when demonstrating the local-only IP-protection narrative and
as a fallback when cloud API access is unavailable.
"""

from __future__ import annotations

import httpx

from app.services.llm.base import LLMClient


class OllamaLLM(LLMClient):
    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        num_predict: int = 500,
        timeout: float = 300.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_predict = num_predict
        self.timeout = timeout

    def query(self, prompt: str) -> str:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.num_predict,
                },
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "") or ""
