"""Groq API client (free tier) implementing the LLMClient interface.

Reads GROQ_API_KEY from the environment. Uses the OpenAI-compatible REST
endpoint via httpx so we don't depend on the groq SDK.
"""

from __future__ import annotations

import os
import time
import httpx

from app.services.llm.base import LLMClient


class GroqLLM(LLMClient):
    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        timeout: float = 120.0,
        rpm_limit: int = 28,
        max_retries: int = 5,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Get a free key at "
                "https://console.groq.com/keys and put it in .env"
            )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.min_interval = 60.0 / max(rpm_limit, 1)
        self.max_retries = max_retries
        self._last_call: float = 0.0

    def _throttle(self) -> None:
        now = time.monotonic()
        wait = self.min_interval - (now - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def query(self, prompt: str) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
            except httpx.RequestError:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                continue

            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt == self.max_retries - 1:
                    resp.raise_for_status()
                wait = 2 ** attempt
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.replace(".", "").isdigit():
                    wait = max(wait, int(float(retry_after)))
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()
            try:
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError):
                return ""

        return ""
