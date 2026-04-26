"""
Privacy Evaluation Module for Local LLM Prompt Sanitizer.

Evaluates how effectively a sanitizer hides Intellectual Property (core concepts
and keyphrases) from a raw prompt T before sending the sanitized prompt T̃ to an
external LLM. This module focuses on *concept-level* privacy — not PII/NER.

Metrics
-------
1. Semantic Distance (D_sem)
   Cosine distance between sentence embeddings: D = 1 - cos(emb(T), emb(T̃)).

2. Keyphrase Inference Risk (Perplexity)
   Top-k keyphrases are extracted from T via KeyBERT. A causal LM (DistilGPT-2)
   then estimates the perplexity of predicting those keyphrases given T̃ as
   context. High perplexity => keyphrases are well-hidden.

3. Composite Privacy Score
   Supports arithmetic/geometric/harmonic aggregation over normalized inputs.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class PrivacyRecord:
    """Holds a single raw/sanitized pair and all computed metrics."""

    raw_prompt: str
    sanitized_prompt: str
    semantic_distance: float = 0.0
    keyphrases: List[str] = field(default_factory=list)
    keyphrase_perplexity: float = 0.0
    d_norm: float = 0.0
    ppl_norm: float = 0.0
    privacy_score_geometric: float = 0.0
    privacy_score_harmonic: float = 0.0
    privacy_score: float = 0.0  # alias to the active composite method


class PrivacyMetric(ABC):
    """Interface that every metric must implement."""

    @abstractmethod
    def compute(self, record: PrivacyRecord) -> None:
        """Compute the metric and mutate *record* in-place."""
        ...


class SemanticDistanceMetric(PrivacyMetric):
    """
    D_sem = 1 - cosine_similarity(emb(T), emb(T̃))

    Uses all-MiniLM-L6-v2 (384-dim, ~22 M params).
    Range [0, 2]; higher => more divergence => better privacy.
    """

    def __init__(self, st_model: SentenceTransformer) -> None:
        self._model = st_model

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom else 0.0

    def compute(self, record: PrivacyRecord) -> None:
        emb_raw, emb_san = self._model.encode(
            [record.raw_prompt, record.sanitized_prompt],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        record.semantic_distance = round(1.0 - self._cosine_sim(emb_raw, emb_san), 6)


class KeyphraseInferenceRiskMetric(PrivacyMetric):
    """
    1. Extract top-k keyphrases from the raw prompt T using KeyBERT.
    2. Construct a probe: "<T̃> The core concepts are: <kp1>, <kp2>, ..."
    3. Measure perplexity of the keyphrase suffix under DistilGPT-2.

    High perplexity => the LM cannot easily infer the original concepts
    from the sanitized text => better privacy.
    """

    _MAX_TOKENS: int = 512

    def __init__(
        self,
        lm_name: str = "distilgpt2",
        st_model: SentenceTransformer | None = None,
        top_k: int = 5,
    ) -> None:
        self._kw_model = KeyBERT(model=st_model)
        self._tokenizer = AutoTokenizer.from_pretrained(lm_name)
        self._lm = AutoModelForCausalLM.from_pretrained(lm_name)
        self._lm.eval()
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._top_k = top_k

    def _extract_keyphrases(self, text: str) -> List[str]:
        keywords = self._kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=self._top_k,
        )
        return [kw for kw, _ in keywords]

    @torch.no_grad()
    def _perplexity(self, context: str, target: str) -> float:
        full = context + " " + target
        enc = self._tokenizer(
            full,
            return_tensors="pt",
            truncation=True,
            max_length=self._MAX_TOKENS,
        )
        input_ids = enc["input_ids"]

        ctx_len = len(
            self._tokenizer(
                context, truncation=True, max_length=self._MAX_TOKENS
            )["input_ids"]
        )

        labels = input_ids.clone()
        labels[0, :ctx_len] = -100

        if (labels[0] != -100).sum() == 0:
            return float("inf")

        loss = self._lm(input_ids=input_ids, labels=labels).loss
        return float(math.exp(loss.item()))

    def compute(self, record: PrivacyRecord) -> None:
        kps = self._extract_keyphrases(record.raw_prompt)
        record.keyphrases = kps

        if not kps:
            record.keyphrase_perplexity = float("inf")
            return

        kp_str = ", ".join(kps)
        probe_ctx = f"{record.sanitized_prompt} The core concepts are:"
        record.keyphrase_perplexity = round(self._perplexity(probe_ctx, kp_str), 4)


class CompositePrivacyScorer:
    """
    Composite Privacy Score in [0, 100].

    Methods:
        arithmetic : alpha * D_norm + beta * PPL_norm
        geometric  : D_norm^alpha * PPL_norm^beta
        harmonic   : (alpha+beta) / (alpha/D_norm + beta/PPL_norm)
    """

    _EPS: float = 1e-6

    def __init__(
        self,
        alpha: float = 0.6,
        beta: float = 0.4,
        ppl_cap: float = 1000.0,
        method: str = "geometric",
    ) -> None:
        if method not in {"arithmetic", "geometric", "harmonic"}:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Use 'arithmetic', 'geometric', or 'harmonic'."
            )
        self._alpha = alpha
        self._beta = beta
        self._ppl_cap = ppl_cap
        self._method = method

    def _normalize_distance(self, d: float) -> float:
        return min(max(d, 0.0), 1.0)

    def _normalize_perplexity(self, p: float) -> float:
        if p == float("inf"):
            return 1.0
        return min(math.log1p(p) / math.log1p(self._ppl_cap), 1.0)

    def _geometric(self, d: float, p: float) -> float:
        d_s = max(d, self._EPS)
        p_s = max(p, self._EPS)
        return (d_s ** self._alpha) * (p_s ** self._beta)

    def _arithmetic(self, d: float, p: float) -> float:
        return self._alpha * d + self._beta * p

    def _harmonic(self, d: float, p: float) -> float:
        d_s = max(d, self._EPS)
        p_s = max(p, self._EPS)
        return (self._alpha + self._beta) / (self._alpha / d_s + self._beta / p_s)

    def score_all(self, record: PrivacyRecord) -> None:
        d = self._normalize_distance(record.semantic_distance)
        p = self._normalize_perplexity(record.keyphrase_perplexity)

        record.d_norm = round(d, 6)
        record.ppl_norm = round(p, 6)
        record.privacy_score_geometric = round(self._geometric(d, p) * 100.0, 2)
        record.privacy_score_harmonic = round(self._harmonic(d, p) * 100.0, 2)

        active = {
            "arithmetic": self._arithmetic(d, p),
            "geometric": self._geometric(d, p),
            "harmonic": self._harmonic(d, p),
        }[self._method]
        record.privacy_score = round(active * 100.0, 2)


class PrivacyEvaluationPipeline:
    """End-to-end evaluation pipeline."""

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        lm_model: str = "distilgpt2",
        top_k: int = 5,
        scorer_kwargs: dict | None = None,
    ) -> None:
        print("[*] Loading models ...")
        st_model = SentenceTransformer(embedding_model)
        self._metrics: list[PrivacyMetric] = [
            SemanticDistanceMetric(st_model=st_model),
            KeyphraseInferenceRiskMetric(
                lm_name=lm_model,
                st_model=st_model,
                top_k=top_k,
            ),
        ]
        self._scorer = CompositePrivacyScorer(**(scorer_kwargs or {}))
        print("[*] All models loaded.\n")

    def evaluate(self, data: Sequence[dict[str, str]]) -> pd.DataFrame:
        records: list[PrivacyRecord] = []

        for idx, entry in enumerate(data):
            rec = PrivacyRecord(
                raw_prompt=entry["raw_prompt"],
                sanitized_prompt=entry["sanitized_prompt"],
            )
            for metric in self._metrics:
                metric.compute(rec)

            self._scorer.score_all(rec)
            records.append(rec)
            print(
                f"  [{idx + 1}/{len(data)}]  "
                f"D_sem={rec.semantic_distance:.4f}  "
                f"PPL={rec.keyphrase_perplexity:.2f}  "
                f"Geo={rec.privacy_score_geometric}  "
                f"Harm={rec.privacy_score_harmonic}"
            )

        return pd.DataFrame(
            [
                {
                    "raw_prompt": r.raw_prompt,
                    "sanitized_prompt": r.sanitized_prompt,
                    "semantic_distance": r.semantic_distance,
                    "keyphrases": r.keyphrases,
                    "keyphrase_perplexity": r.keyphrase_perplexity,
                    "d_norm": r.d_norm,
                    "ppl_norm": r.ppl_norm,
                    "privacy_score_geometric": r.privacy_score_geometric,
                    "privacy_score_harmonic": r.privacy_score_harmonic,
                    "privacy_score": r.privacy_score,
                }
                for r in records
            ]
        )


if __name__ == "__main__":
    test_data = [
        {
            "raw_prompt": (
                "We are building a drone-based delivery network that uses "
                "reinforcement learning for real-time route optimization in "
                "dense urban environments. Our proprietary swarm coordination "
                "algorithm reduces collision risk by 90%."
            ),
            "sanitized_prompt": (
                "We are building a drone-based delivery network that uses "
                "reinforcement learning for route optimization in urban areas. "
                "Our swarm coordination algorithm reduces collision risk."
            ),
        },
        {
            "raw_prompt": (
                "We are building a drone-based delivery network that uses "
                "reinforcement learning for real-time route optimization in "
                "dense urban environments. Our proprietary swarm coordination "
                "algorithm reduces collision risk by 90%."
            ),
            "sanitized_prompt": (
                "A logistics company is exploring autonomous vehicle routing "
                "using adaptive planning methods to improve safety and "
                "efficiency in populated regions."
            ),
        },
    ]

    pipeline = PrivacyEvaluationPipeline()
    results = pipeline.evaluate(test_data)

    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.width", 200)

    print("\n" + "=" * 120)
    print("PRIVACY EVALUATION RESULTS  (geometric vs. harmonic composite)")
    print("=" * 120)
    print(
        results[
            [
                "semantic_distance",
                "keyphrase_perplexity",
                "d_norm",
                "ppl_norm",
                "privacy_score_geometric",
                "privacy_score_harmonic",
            ]
        ].to_string()
    )

    print(
        f"\nMean Geometric Score : {results['privacy_score_geometric'].mean():.2f}"
    )
    print(
        f"Mean Harmonic  Score : {results['privacy_score_harmonic'].mean():.2f}"
    )
    print(
        "\nNote: H <= G always. The gap (G - H) grows when the two normalized\n"
        "      metrics are imbalanced -- harmonic punishes asymmetry harder."
    )
