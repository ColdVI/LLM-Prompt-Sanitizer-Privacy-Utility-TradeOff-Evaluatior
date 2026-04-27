from llm.base import LLMClient

__all__ = ["LLMClient"]


def build_llm(provider: str, model: str | None = None) -> LLMClient:
    """Factory used by scripts that take --provider on the CLI."""
    if provider == "gemini":
        from llm.gemini_client import GeminiLLM
        return GeminiLLM(model=model or "gemini-2.5-flash-lite")
    raise ValueError(f"Unknown LLM provider: {provider}")
