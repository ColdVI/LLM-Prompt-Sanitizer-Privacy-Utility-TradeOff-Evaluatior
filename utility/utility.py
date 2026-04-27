"""Composite utility scorer for the local-LLM prompt-sanitizer project.

Implements the multi-metric utility definition used in the final 250-case
evaluation:

    U_final = w_embed * U_embed + w_bert * U_bert + w_judge * U_judge

with default weights:

    w_embed = 0.3, w_bert = 0.2, w_judge = 0.5

U_rouge (longest-common-subsequence F1) is still computable as an audit
column, but is no longer part of the composite. ROUGE-L was found to
penalize semantically-equivalent paraphrases too aggressively to serve
as a utility signal; an LLM-as-judge similarity score replaces it.

A sanitized prompt is considered "utility preserving" when U_final >= tau
(default tau = 0.70). Aggregated across the dataset, the fraction of
preserved cases is reported as the Utility Preservation Rate (UPR).

All component metrics compare the TARGET LLM's response to the raw prompt
against its response to the sanitized prompt — not the prompts themselves.

When ``use_real_metrics=True`` (the default), this class uses the project
metrics exactly as specified and raises if the required libraries cannot be
loaded. ``use_real_metrics=False`` is reserved for lightweight fallback
testing with pure-python approximations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List


@dataclass
class UtilityScore:
    u_embed: float
    u_bert: float
    u_judge: float
    u_final: float
    preserved: bool
    u_rouge: float = 0.0  # audit-only; not in composite


class UtilityScorer:

    # these parts include adjustable w_embed, w_bert, w_judge multipliers for testing
    def __init__(
        self,
        tau: float = 0.7,
        w_embed: float = 0.3,
        w_bert: float = 0.2,
        w_judge: float = 0.5,
        embed_model: str = "all-MiniLM-L6-v2",
        bert_model: str = "distilbert-base-uncased",
        use_real_metrics: bool = True,
    ):
        self._validate_tau(tau)
        self._validate_weights(w_embed, w_bert, w_judge)

        self.tau = tau
        self.w_embed = w_embed
        self.w_bert = w_bert
        self.w_judge = w_judge
        self.embed_model = embed_model
        self.bert_model = bert_model
        self.use_real_metrics = use_real_metrics
        self._embedder: Any | None = None
        self._bert_scorer: Any | None = None
        self._rouge_scorer: Any | None = None
        self._embedder_error: Exception | None = None
        self._bert_scorer_error: Exception | None = None
        self._rouge_scorer_error: Exception | None = None

    # ---------- component metrics ----------

    def u_embed(self, r_raw: str, r_san: str) -> float:
        """Sentence-BERT cosine similarity between two responses."""
        blank_score = self._blank_pair_score(r_raw, r_san)
        if blank_score is not None:
            return blank_score
        if not self.use_real_metrics:
            return self._clamp01(self._jaccard(r_raw, r_san))

        embedder = self._get_embedder()
        import numpy as np
        embs = embedder.encode(
            [r_raw, r_san], convert_to_numpy=True, normalize_embeddings=True
        )
        return self._clamp01(float(np.dot(embs[0], embs[1])))

    def u_bert(self, r_raw: str, r_san: str) -> float:
        """BERTScore F1 between two responses."""
        blank_score = self._blank_pair_score(r_raw, r_san)
        if blank_score is not None:
            return blank_score
        if not self.use_real_metrics:
            return self._clamp01(self._unigram_f1(r_raw, r_san))

        scorer = self._get_bert_scorer()
        _, _, f1 = scorer.score([r_san], [r_raw], verbose=False, batch_size=1)
        return self._clamp01(float(f1[0]))

    def u_rouge(self, r_raw: str, r_san: str) -> float:
        """ROUGE-L F1 between two responses."""
        blank_score = self._blank_pair_score(r_raw, r_san)
        if blank_score is not None:
            return blank_score
        if not self.use_real_metrics:
            return self._lcs_f1(r_raw, r_san)

        scorer = self._get_rouge_scorer()
        return float(scorer.score(r_raw, r_san)["rougeL"].fmeasure)

    # ---------- composite ----------

    def combine_scores(self, u_embed: float, u_bert: float, u_judge: float) -> float:
        """Combine already-computed component scores into U_final."""
        return self._clamp01(
            self.w_embed * u_embed +
            self.w_bert * u_bert +
            self.w_judge * u_judge
        )

    def score(self, r_raw: str, r_san: str, u_judge: float | None = None) -> UtilityScore:
        """Score one (r_raw, r_san) pair.

        ``u_judge`` is supplied externally because it requires an LLM call.
        When omitted, U_final is computed with u_judge=0 — useful only for
        local sanity checks; production runs must pass a real judge score.
        """
        e = self.u_embed(r_raw, r_san)
        b = self.u_bert(r_raw, r_san)
        r = self.u_rouge(r_raw, r_san)  # audit-only; not in composite
        j = u_judge if u_judge is not None else 0.0
        final = self.combine_scores(e, b, j)
        return UtilityScore(
            u_embed=e, u_bert=b, u_rouge=r, u_judge=j,
            u_final=final, preserved=(final >= self.tau),
        )

    # ---------- batch helper (efficient when using Sentence-BERT) ----------

    def u_embed_batch(self, raws: List[str], sans: List[str]) -> List[float]:
        if len(raws) != len(sans):
            raise ValueError("raws and sans must have the same length")

        if not self.use_real_metrics:
            return [self.u_embed(a, b) for a, b in zip(raws, sans)]

        embedder = self._get_embedder()
        scores = [0.0] * len(raws)
        active_indices: List[int] = []
        active_raws: List[str] = []
        active_sans: List[str] = []

        for idx, (raw, san) in enumerate(zip(raws, sans)):
            blank_score = self._blank_pair_score(raw, san)
            if blank_score is not None:
                scores[idx] = blank_score
                continue
            active_indices.append(idx)
            active_raws.append(raw)
            active_sans.append(san)

        if not active_indices:
            return scores

        import numpy as np
        all_embs = embedder.encode(
            active_raws + active_sans, convert_to_numpy=True, normalize_embeddings=True
        )
        n = len(active_raws)
        raw_embs, san_embs = all_embs[:n], all_embs[n:]
        for idx, emb_idx in enumerate(active_indices):
            scores[emb_idx] = self._clamp01(float(np.dot(raw_embs[idx], san_embs[idx])))
        return scores

    # ---------- lazy loaders ----------

    def _get_embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        if self._embedder_error is not None:
            raise RuntimeError(
                "Sentence-BERT embedder could not be loaded for U_embed."
            ) from self._embedder_error

        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embed_model)
            return self._embedder
        except Exception as exc:
            self._embedder_error = exc
            raise RuntimeError(
                "Failed to load sentence-transformers model "
                f"{self.embed_model!r} for U_embed."
            ) from exc

    def _get_bert_scorer(self) -> Any:
        if self._bert_scorer is not None:
            return self._bert_scorer
        if self._bert_scorer_error is not None:
            raise RuntimeError(
                "BERTScorer could not be loaded for U_bert."
            ) from self._bert_scorer_error

        try:
            import os
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
            from bert_score import BERTScorer

            self._bert_scorer = BERTScorer(
                model_type=self.bert_model,
                lang="en",
                rescale_with_baseline=True,
                batch_size=1,
                nthreads=1,
            )
            return self._bert_scorer
        except Exception as exc:
            self._bert_scorer_error = exc
            raise RuntimeError(
                "Failed to initialize bert-score with "
                f"model {self.bert_model!r}."
            ) from exc

    def _get_rouge_scorer(self) -> Any:
        if self._rouge_scorer is not None:
            return self._rouge_scorer
        if self._rouge_scorer_error is not None:
            raise RuntimeError(
                "ROUGE scorer could not be loaded for U_rouge."
            ) from self._rouge_scorer_error

        try:
            from rouge_score import rouge_scorer

            self._rouge_scorer = rouge_scorer.RougeScorer(
                ["rougeL"], use_stemmer=True
            )
            return self._rouge_scorer
        except Exception as exc:
            self._rouge_scorer_error = exc
            raise RuntimeError(
                "Failed to initialize ROUGE-L scorer."
            ) from exc

    # ---------- fallbacks (pure python, no external libs) ----------

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        sa, sb = set(a.lower().split()), set(b.lower().split())
        return len(sa & sb) / max(len(sa | sb), 1)

    @staticmethod
    def _unigram_f1(a: str, b: str) -> float:
        ta, tb = a.lower().split(), b.lower().split()
        if not ta or not tb:
            return 0.0
        common = set(ta) & set(tb)
        p = len(common) / len(set(tb))
        r = len(common) / len(set(ta))
        return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)

    @staticmethod
    def _lcs_f1(a: str, b: str) -> float:
        ta, tb = a.lower().split(), b.lower().split()
        if not ta or not tb:
            return 0.0
        n, m = len(ta), len(tb)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i][j] = (
                    dp[i - 1][j - 1] + 1 if ta[i - 1] == tb[j - 1]
                    else max(dp[i - 1][j], dp[i][j - 1])
                )
        lcs = dp[n][m]
        p, r = lcs / m, lcs / n
        return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)

    @staticmethod
    def _blank_pair_score(a: str, b: str) -> float | None:
        a_blank = not a.strip()
        b_blank = not b.strip()
        if a_blank and b_blank:
            return 1.0
        if a_blank or b_blank:
            return 0.0
        return None

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, value))

    @staticmethod
    def _validate_tau(tau: float) -> None:
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"tau must be in [0, 1], got {tau}")

    @staticmethod
    def _validate_weights(w_embed: float, w_bert: float, w_judge: float) -> None:
        weights = (w_embed, w_bert, w_judge)
        if any(weight < 0.0 for weight in weights):
            raise ValueError(f"weights must be non-negative, got {weights}")
        total = sum(weights)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "weights must sum to 1.0 in (embed, bert, judge) order, "
                f"got {weights} (sum={total})"
            )
