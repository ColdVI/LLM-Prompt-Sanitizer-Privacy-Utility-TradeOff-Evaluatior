"""Gemini API client (free tier) implementing the LLMClient interface.

Reads GEMINI_API_KEY from the environment. Uses the REST endpoint
directly via httpx so we don't depend on the google-genai SDK.
"""

from __future__ import annotations

import os
import time
import httpx

from app.services.llm.base import LLMClient


class GeminiLLM(LLMClient):
    def __init__(
        self,
        model: str = "gemini-2.5-flash-lite",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 800,
        timeout: float = 120.0,
        rpm_limit: int = 14,
        max_retries: int = 5,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Get a free key at "
                "https://aistudio.google.com/app/apikey and put it in .env"
            )
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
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
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
            except httpx.RequestError as exc:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
                continue

            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt == self.max_retries - 1:
                    resp.raise_for_status()
                wait = 2 ** attempt
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    wait = max(wait, int(retry_after))
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                # Empty response (e.g. blocked by safety filters); return ""
                # so downstream metric handlers can treat it as a blank pair.
                return ""

        return ""
