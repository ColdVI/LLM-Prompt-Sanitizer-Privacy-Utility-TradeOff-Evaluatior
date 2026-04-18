from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Target LLM interface used by the utility evaluation pipeline.

    Any class that implements `query(prompt) -> str` can be substituted —
    this keeps offline mocks and real API clients interchangeable.
    """

    @abstractmethod
    def query(self, prompt: str) -> str:
        ...
