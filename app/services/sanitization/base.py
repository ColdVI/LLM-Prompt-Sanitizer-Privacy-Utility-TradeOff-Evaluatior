from abc import ABC, abstractmethod
from typing import List

class BaseSanitizer(ABC):
    @abstractmethod
    def sanitize(self, text: str) -> str:
        """Sanitize a single string."""
        pass

    def sanitize_batch(self, texts: List[str]) -> List[str]:
        """Sanitize a batch of strings. Can be overridden for optimized batch processing."""
        return [self.sanitize(text) for text in texts]
