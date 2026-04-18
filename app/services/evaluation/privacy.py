import spacy
from typing import List, Set

class PrivacyEvaluator:
    def __init__(self, model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(model)
        except OSError:
            from spacy.cli import download
            download(model)
            self.nlp = spacy.load(model)

    def _extract_sensitive_terms(self, text: str) -> Set[str]:
        """Extracts potentially sensitive terms (Entities) from text."""
        doc = self.nlp(text)
        return {ent.text.lower() for ent in doc.ents if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "EMAIL"]}

    def evaluate_privacy(self, original_text: str, sanitized_text: str) -> float:
        """
        Simulates a re-identification attack.
        Score 1.0 means PERFECT privacy (0 sensitive terms leaked).
        Score 0.0 means NO privacy (all sensitive terms leaked).
        """
        original_sensitive = self._extract_sensitive_terms(original_text)
        if not original_sensitive:
            return 1.0 # No sensitive data to leak

        sanitized_lower = sanitized_text.lower()
        leaked_count = 0
        for term in original_sensitive:
            if term in sanitized_lower:
                leaked_count += 1
        
        leakage_ratio = leaked_count / len(original_sensitive)
        return 1.0 - leakage_ratio
