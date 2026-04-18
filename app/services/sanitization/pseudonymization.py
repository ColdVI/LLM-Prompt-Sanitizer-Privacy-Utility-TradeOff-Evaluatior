import spacy
import hashlib
from typing import List, Dict
from app.services.sanitization.base import BaseSanitizer

class PseudonymizationSanitizer(BaseSanitizer):
    def __init__(self, salt: str = "s3cr3t_s4lt", model: str = "en_core_web_sm"):
        self.salt = salt
        try:
            self.nlp = spacy.load(model)
        except OSError:
            from spacy.cli import download
            download(model)
            self.nlp = spacy.load(model)
            
    def _generate_pseudonym(self, text: str, label: str) -> str:
        # Create a deterministic hash
        hash_input = f"{text}{self.salt}".encode("utf-8")
        hash_digest = hashlib.sha256(hash_input).hexdigest()
        # Take first 6 chars for brevity
        short_hash = hash_digest[:6]
        return f"{label}_{short_hash}"

    def sanitize(self, text: str) -> str:
        doc = self.nlp(text)
        sanitized_text = text
        for ent in reversed(doc.ents):
            if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "EMAIL"]:
                pseudonym = self._generate_pseudonym(ent.text, ent.label_)
                sanitized_text = sanitized_text[:ent.start_char] + pseudonym + sanitized_text[ent.end_char:]
        return sanitized_text
