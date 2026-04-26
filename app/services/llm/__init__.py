from app.services.llm.base import LLMClient
from app.services.llm.mock import MockLLM

__all__ = ["LLMClient", "MockLLM"]


def build_llm(provider: str, model: str | None = None) -> LLMClient:
    """Factory used by scripts that take --provider on the CLI."""
    if provider == "mock":
        return MockLLM(seed=42)
    if provider == "ollama":
        from app.services.llm.ollama_client import OllamaLLM
        return OllamaLLM(model=model or "llama3.2:3b")
    if provider == "openai":
        from app.services.llm.openai_client import OpenAILLM
        return OpenAILLM(model=model or "gpt-4o-mini")
    if provider == "gemini":
        from app.services.llm.gemini_client import GeminiLLM
        return GeminiLLM(model=model or "gemini-2.5-flash-lite")
    if provider == "groq":
        from app.services.llm.groq_client import GroqLLM
        return GroqLLM(model=model or "llama-3.3-70b-versatile")
    raise ValueError(f"Unknown LLM provider: {provider}")
