import spacy
from typing import List
from app.services.sanitization.base import BaseSanitizer

class RedactionSanitizer(BaseSanitizer):
    def __init__(self, model: str = "en_core_web_sm"):
        # Load the SpaCy model. In a real app, this should be loaded once globally.
        # Check if model is loaded, if not load it.
        try:
            self.nlp = spacy.load(model)
        except OSError:
            from spacy.cli import download
            download(model)
            self.nlp = spacy.load(model)

    def sanitize(self, text: str) -> str:
        doc = self.nlp(text)
        sanitized_text = text
        # Process entities in reverse order to preserve indices
        for ent in reversed(doc.ents):
            if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "DATE", "EMAIL"]:
               replacement = f"[{ent.label_}]"
               sanitized_text = sanitized_text[:ent.start_char] + replacement + sanitized_text[ent.end_char:]
        return sanitized_text
