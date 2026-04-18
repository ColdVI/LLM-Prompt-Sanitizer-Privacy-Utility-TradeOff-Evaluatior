import os
from app.services.llm.base import LLMClient


class OpenAILLM(LLMClient):
    """OpenAI Chat Completions wrapper used as the target LLM.

    API key resolution order:
      1. `api_key` argument
      2. OPENAI_API_KEY environment variable (including anything loaded from
         a `.env` file if `python-dotenv` is used at startup)

    Defaults to temperature=0 to mitigate LLM non-determinism; same prompt ->
    same response reduces variance in utility scores across repeat runs.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ):
        from openai import OpenAI

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "No OpenAI API key found. Pass api_key=... or set OPENAI_API_KEY."
            )
        self.client = OpenAI(api_key=resolved_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def query(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""
