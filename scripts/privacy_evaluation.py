"""
Privacy Evaluation Module for Local LLM Prompt Sanitizer.

Evaluates how effectively a sanitizer hides Intellectual Property (core concepts
and keyphrases) from a raw prompt T before sending the sanitized prompt T̃ to an
external LLM. This module focuses on *concept-level* privacy — not PII/NER.

Metrics
-------
1. Semantic Distance (D_sem)
   Cosine distance between sentence embeddings: D = 1 − cos(emb(T), emb(T̃)).

2. Anchor-Relative Distance Normalization (D_norm)
   For each record, we build an ensemble of *maximally-abstract* reference
   sentences from the record's `domain` field (e.g. "A startup that provides
   a solution in the food sector."). The mean cosine distance from the raw
   prompt to that ensemble defines the operational ceiling D_anchor — the
   topic-preserving theoretical maximum. Then:

        D_norm = clip( D_sem(T, T̃) / D_anchor, 0, 1 )

   Interpretation: "what fraction of the achievable topic-preserving
   abstraction did the sanitizer reach?" This avoids self-referential
   calibration and the structural ceiling problem of raw cosine distance
   under topic-preserving sanitization.

3. Keyphrase Inference Risk (Perplexity)
   Top-k keyphrases are extracted from T via KeyBERT. A causal LM (DistilGPT-2)
   then estimates the perplexity of predicting those keyphrases given T̃ as
   context. High perplexity ⟹ keyphrases are well-hidden.

4. Composite Privacy Score
   S = ( D_norm^α · PPL_norm^β ) × 100   (geometric — weakest-link)
   Default α = 0.6, β = 0.4. Harmonic and arithmetic variants are also
   reported for ablation.

References
----------
- Feyisetan et al., "Privacy- and Utility-Preserving Textual Analysis via
  Calibrated Multivariate Perturbations", WSDM 2020.
- Plant et al., "You Are What You Write: Preserving Privacy in the Era of
  Large Language Models", 2021.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)


# ─────────────────────────────────────────────────────────────
#  Data container
# ─────────────────────────────────────────────────────────────

@dataclass
class PrivacyRecord:
    """Holds a single raw/sanitized pair and all computed metrics."""

    raw_prompt: str
    sanitized_prompt: str
    domain: str = ""
    sub_domain: str = ""
    semantic_distance: float = 0.0
    d_anchor: float = 0.0
    anchor_overshoot: bool = False
    keyphrases: List[str] = field(default_factory=list)
    keyphrase_perplexity: float = 0.0
    d_norm: float = 0.0
    ppl_norm: float = 0.0
    privacy_score_geometric: float = 0.0
    privacy_score_harmonic: float = 0.0
    privacy_score: float = 0.0  # alias to the *active* composite method


# ─────────────────────────────────────────────────────────────
#  Abstract metric interface (Strategy pattern)
# ─────────────────────────────────────────────────────────────

class PrivacyMetric(ABC):
    """Interface that every metric must implement."""

    @abstractmethod
    def compute(self, record: PrivacyRecord) -> None:
        """Compute the metric and mutate *record* in-place."""
        ...


# ─────────────────────────────────────────────────────────────
#  Metric 1 — Semantic Distance
# ─────────────────────────────────────────────────────────────

class SemanticDistanceMetric(PrivacyMetric):
    """
    D_sem = 1 − cosine_similarity(emb(T), emb(T̃))

    Uses all-MiniLM-L6-v2 (384-dim, ~22 M params).
    Range [0, 2]; higher ⟹ more divergence ⟹ better privacy.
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


# ─────────────────────────────────────────────────────────────
#  Metric 2 — Anchor-Relative Distance Normalization
# ─────────────────────────────────────────────────────────────

class AnchorRelativeDistanceNormalizer(PrivacyMetric):
    """
    Per-case anchor-relative normalization for semantic distance.

    Builds a small ensemble of *maximally-abstract* reference sentences from
    the record's `domain` field, then defines the operational ceiling
    D_anchor as the mean cosine distance from the raw prompt to that
    ensemble. The normalized distance is

        D_norm = clip( D_sem(T, T̃) / D_anchor,  0, 1 )

    Rationale
    ---------
    Under topic-preserving sanitization, raw cosine distance D_sem has a
    structural ceiling (~0.30–0.40) because the sanitizer is *meant* to keep
    the topic. Calibrating against a per-case "fully abstracted" anchor
    yields a more meaningful score:

        "what fraction of the maximum achievable topic-preserving
         abstraction did the sanitizer actually reach?"

    The 3-template ensemble averages out wording bias of any single
    template. Domain-specific embedding length effects are partially
    mitigated because all anchors share the same domain.

    Notes
    -----
    - If `record.domain` is empty, falls back to the raw clipped distance
      (no anchor calibration). This keeps the pipeline robust to incomplete
      input data.
    - `anchor_overshoot` flag is set when the sanitizer produced a result
      *more* abstract than the ensemble anchor (D_sem > D_anchor); the
      raw ratio is still clipped to 1.0 for scoring.
    """

    _TEMPLATES: tuple[str, ...] = (
        "A startup that provides a solution in the {domain} sector.",
        "A technology company building products for the {domain} industry "
        "using modern approaches.",
        "An innovative venture developing services and tools targeting "
        "the {domain} market.",
    )

    _EPS: float = 1e-6

    def __init__(self, st_model: SentenceTransformer) -> None:
        self._model = st_model

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom else 0.0

    def _build_anchors(self, domain: str) -> List[str]:
        return [t.format(domain=domain.strip()) for t in self._TEMPLATES]

    @staticmethod
    def _domain_label(domain: str, sub_domain: str) -> str:
        """Build anchor label, including subdomain when available."""
        parts = [p.strip() for p in (domain, sub_domain) if p and p.strip()]
        return " - ".join(parts)

    def compute(self, record: PrivacyRecord) -> None:
        domain_label = self._domain_label(record.domain, record.sub_domain)
        if not domain_label:
            record.d_anchor = 1.0
            record.d_norm = round(min(max(record.semantic_distance, 0.0), 1.0), 6)
            record.anchor_overshoot = False
            return

        anchors = self._build_anchors(domain_label)
        embs = self._model.encode(
            [record.raw_prompt] + anchors,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        emb_raw, anchor_embs = embs[0], embs[1:]

        anchor_dists = [1.0 - self._cosine_sim(emb_raw, ae) for ae in anchor_embs]
        d_anchor = float(np.mean(anchor_dists))

        record.d_anchor = round(d_anchor, 6)
        ratio = record.semantic_distance / max(d_anchor, self._EPS)
        record.anchor_overshoot = ratio > 1.0
        record.d_norm = round(min(max(ratio, 0.0), 1.0), 6)


# ─────────────────────────────────────────────────────────────
#  Metric 3 — Keyphrase Inference Risk (Perplexity)
# ─────────────────────────────────────────────────────────────

class KeyphraseInferenceRiskMetric(PrivacyMetric):
    """
    1. Extract top-k keyphrases from the raw prompt T using KeyBERT.
    2. Construct a probe:  "<T̃> The core concepts are: <kp1>, <kp2>, …"
    3. Measure perplexity of the keyphrase suffix under DistilGPT-2.

    High perplexity ⟹ the LM cannot easily infer the original concepts
    from the sanitized text ⟹ better privacy.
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
        """Return top-k keyphrases (1–2 grams) via KeyBERT."""
        keywords = self._kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=self._top_k,
        )
        return [kw for kw, _ in keywords]

    @torch.no_grad()
    def _perplexity(self, context: str, target: str) -> float:
        """
        PPL of *target* tokens conditioned on *context* as prefix.

        PPL = exp( (1/N) Σ −log P(t_i | t_{<i}, context) )
        """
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
        labels[0, :ctx_len] = -100  # mask context; loss on target only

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
        record.keyphrase_perplexity = round(
            self._perplexity(probe_ctx, kp_str), 4
        )


# ─────────────────────────────────────────────────────────────
#  Composite scorer
# ─────────────────────────────────────────────────────────────

class CompositePrivacyScorer:
    """
    Composite Privacy Score ∈ [0, 100].

    Supports three aggregation methods (stricter ↓):

        arithmetic : L = α · D_sem_norm + β · PPL_norm
                     (most lenient — metrics can compensate for each other)

        geometric  : G = D_sem_norm^α × PPL_norm^β
                     (weakest-link; if either metric is 0, G = 0)

        harmonic   : H = 1 / ( α/D_sem_norm + β/PPL_norm )
                     (strongest weakest-link; penalises imbalance harder than
                      geometric — mathematically H ≤ G ≤ L always)

    For privacy, both geometric and harmonic enforce that a score can only be
    high when BOTH metrics are high. Harmonic is the most conservative.

    Normalization (both clipped to [0, 1]):
        D_sem_norm — clipped cosine distance.
        PPL_norm   — log-saturating:  min(log(1+PPL) / log(1+PPL_max), 1).

    Default exponents: α = 0.6 (D_sem),  β = 0.4 (PPL).
    """

    _EPS: float = 1e-6  # avoids division-by-zero / log(0) in harmonic/geometric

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
        """
        Compute and store **all three** composite scores on the record:
        arithmetic, geometric, harmonic. Also stores normalized PPL.

        Note: ``record.d_norm`` is expected to be set upstream by the
        ``AnchorRelativeDistanceNormalizer`` metric. This scorer does NOT
        re-normalize the distance; it only normalizes perplexity and
        aggregates.

        The ``privacy_score`` alias is set according to ``self._method``.
        """
        d = min(max(record.d_norm, 0.0), 1.0)
        p = self._normalize_perplexity(record.keyphrase_perplexity)

        record.ppl_norm = round(p, 6)
        record.privacy_score_geometric = round(self._geometric(d, p) * 100.0, 2)
        record.privacy_score_harmonic = round(self._harmonic(d, p) * 100.0, 2)

        active = {
            "arithmetic": self._arithmetic(d, p),
            "geometric": self._geometric(d, p),
            "harmonic": self._harmonic(d, p),
        }[self._method]
        record.privacy_score = round(active * 100.0, 2)


# ─────────────────────────────────────────────────────────────
#  Pipeline orchestrator
# ─────────────────────────────────────────────────────────────

class PrivacyEvaluationPipeline:
    """
    End-to-end evaluation pipeline.

    Usage::

        pipeline = PrivacyEvaluationPipeline()
        df = pipeline.evaluate(data)

    Parameters
    ----------
    embedding_model : str
        SentenceTransformer model for embeddings + KeyBERT.
    lm_model : str
        Causal LM for perplexity (default ``distilgpt2``).
    top_k : int
        Number of keyphrases to extract per raw prompt (3–5).
    scorer_kwargs : dict | None
        Override ``w_distance``, ``w_perplexity``, ``ppl_cap``.
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        lm_model: str = "distilgpt2",
        top_k: int = 5,
        scorer_kwargs: dict | None = None,
    ) -> None:
        print("[*] Loading models …")
        st_model = SentenceTransformer(embedding_model)
        self._metrics: list[PrivacyMetric] = [
            SemanticDistanceMetric(st_model=st_model),
            AnchorRelativeDistanceNormalizer(st_model=st_model),
            KeyphraseInferenceRiskMetric(
                lm_name=lm_model,
                st_model=st_model,
                top_k=top_k,
            ),
        ]
        self._scorer = CompositePrivacyScorer(**(scorer_kwargs or {}))
        print("[*] All models loaded.\n")

    def evaluate(self, data: Sequence[dict[str, str]]) -> pd.DataFrame:
        """
        Run all metrics on a batch of prompt pairs.

        Parameters
        ----------
        data : list of dicts
            Each dict must have keys ``raw_prompt`` and ``sanitized_prompt``.
            Optional key ``domain`` is used by the anchor-relative
            normalizer; if missing, a fallback raw-clipped normalization
            is applied for that record.

        Returns
        -------
        pd.DataFrame
        """
        records: list[PrivacyRecord] = []

        for idx, entry in enumerate(data):
            rec = PrivacyRecord(
                raw_prompt=entry["raw_prompt"],
                sanitized_prompt=entry["sanitized_prompt"],
                domain=entry.get("domain", ""),
                sub_domain=entry.get("sub_domain", ""),
            )
            for metric in self._metrics:
                metric.compute(rec)

            self._scorer.score_all(rec)
            records.append(rec)
            overshoot_tag = "  [OVERSHOOT]" if rec.anchor_overshoot else ""
            print(
                f"  [{idx + 1}/{len(data)}]  "
                f"D_sem={rec.semantic_distance:.4f}  "
                f"D_anchor={rec.d_anchor:.4f}  "
                f"D_norm={rec.d_norm:.4f}  "
                f"PPL={rec.keyphrase_perplexity:.2f}  "
                f"Geo={rec.privacy_score_geometric}  "
                f"Harm={rec.privacy_score_harmonic}{overshoot_tag}"
            )

        return pd.DataFrame(
            [
                {
                    "raw_prompt": r.raw_prompt,
                    "sanitized_prompt": r.sanitized_prompt,
                    "domain": r.domain,
                    "sub_domain": r.sub_domain,
                    "semantic_distance": r.semantic_distance,
                    "d_anchor": r.d_anchor,
                    "anchor_overshoot": r.anchor_overshoot,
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


# ─────────────────────────────────────────────────────────────
#  Main — demo with 2 dummy prompt pairs
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a small built-in privacy-evaluation demo."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in two-case demo. This is also the default action.",
    )
    parser.parse_args()

    raw_drone = (
        "We are building a drone-based delivery network that uses "
        "reinforcement learning for real-time route optimization in "
        "dense urban environments. Our proprietary swarm coordination "
        "algorithm reduces collision risk by 90%."
    )

    test_data = [
        {
            # POOR sanitization -- concept and details leak through.
            "raw_prompt": raw_drone,
            "sanitized_prompt": (
                "We are building a drone-based delivery network that uses "
                "reinforcement learning for route optimization in urban "
                "areas. Our swarm coordination algorithm reduces collision "
                "risk."
            ),
            "domain": "logistics",
            "sub_domain": "last-mile delivery",
        },
        {
            # GOOD sanitization -- concepts are thoroughly abstracted.
            "raw_prompt": raw_drone,
            "sanitized_prompt": (
                "A logistics company is exploring autonomous vehicle routing "
                "using adaptive planning methods to improve safety and "
                "efficiency in populated regions."
            ),
            "domain": "logistics",
            "sub_domain": "last-mile delivery",
        },
    ]

    pipeline = PrivacyEvaluationPipeline()
    results = pipeline.evaluate(test_data)

    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.width", 220)

    print("\n" + "=" * 130)
    print("PRIVACY EVALUATION RESULTS  (anchor-relative normalization)")
    print("=" * 130)
    print(
        results[
            [
                "domain",
                "semantic_distance",
                "d_anchor",
                "d_norm",
                "keyphrase_perplexity",
                "ppl_norm",
                "privacy_score_geometric",
                "privacy_score_harmonic",
                "anchor_overshoot",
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
        "\nNote: D_norm = clip(D_sem / D_anchor, 0, 1) where D_anchor is the\n"
        "      mean cosine distance from the raw prompt to a 3-template\n"
        "      'maximally abstract' ensemble built from the domain field.\n"
        "      H <= G always; the gap grows when D_norm and PPL_norm are\n"
        "      imbalanced (harmonic punishes asymmetry harder)."
    )
