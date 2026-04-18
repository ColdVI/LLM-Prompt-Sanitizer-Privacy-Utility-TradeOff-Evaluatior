"""Composite utility scorer for the local-LLM prompt-sanitizer project.

Implements the multi-metric utility definition from the project slides:

    U_final = 0.5 * U_embed + 0.3 * U_bert + 0.2 * U_rouge

A sanitized prompt is considered "utility preserving" when U_final >= tau
(default tau = 0.80). Aggregated across the dataset, the fraction of
preserved cases is reported as the Utility Preservation Rate (UPR).

All three metrics compare the TARGET LLM's response to the raw prompt
against its response to the sanitized prompt — not the prompts themselves.

Real-metric dependencies (sentence-transformers, bert-score, rouge-score)
are loaded lazily; if any are missing, the scorer falls back to a pure-
python approximation so the pipeline still runs.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class UtilityScore:
    u_embed: float
    u_bert: float
    u_rouge: float
    u_final: float
    preserved: bool


class UtilityScorer:
    def __init__(
        self,
        tau: float = 0.80,
        w_embed: float = 0.5,
        w_bert: float = 0.3,
        w_rouge: float = 0.2,
        embed_model: str = "all-MiniLM-L6-v2",
        bert_model: str = "distilbert-base-uncased",
        use_real_metrics: bool = True,
    ):
        self.tau = tau
        self.w_embed = w_embed
        self.w_bert = w_bert
        self.w_rouge = w_rouge
        self.bert_model = bert_model
        self.use_real_metrics = use_real_metrics
        self._embedder = None

        if use_real_metrics:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(embed_model)
            except Exception as e:
                print(f"[UtilityScorer] Sentence-BERT unavailable ({e}); "
                      f"using token-overlap fallback for U_embed.")
                self.use_real_metrics = False

    # ---------- component metrics ----------

    def u_embed(self, r_raw: str, r_san: str) -> float:
        """Sentence-BERT cosine similarity between two responses."""
        if self._embedder is None:
            return self._jaccard(r_raw, r_san)
        import numpy as np
        embs = self._embedder.encode(
            [r_raw, r_san], convert_to_numpy=True, normalize_embeddings=True
        )
        return float(np.dot(embs[0], embs[1]))

    def u_bert(self, r_raw: str, r_san: str) -> float:
        """BERTScore F1 between two responses."""
        if not self.use_real_metrics:
            return self._unigram_f1(r_raw, r_san)
        try:
            from bert_score import score as bert_score_fn
            _, _, f1 = bert_score_fn(
                [r_san], [r_raw], lang="en",
                model_type=self.bert_model,
                verbose=False, batch_size=1,
            )
            return float(f1[0])
        except Exception:
            return self._unigram_f1(r_raw, r_san)

    def u_rouge(self, r_raw: str, r_san: str) -> float:
        """ROUGE-L F1 between two responses."""
        if not self.use_real_metrics:
            return self._lcs_f1(r_raw, r_san)
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            return float(scorer.score(r_raw, r_san)["rougeL"].fmeasure)
        except Exception:
            return self._lcs_f1(r_raw, r_san)

    # ---------- composite ----------

    def score(self, r_raw: str, r_san: str) -> UtilityScore:
        e = self.u_embed(r_raw, r_san)
        b = self.u_bert(r_raw, r_san)
        r = self.u_rouge(r_raw, r_san)
        final = self.w_embed * e + self.w_bert * b + self.w_rouge * r
        return UtilityScore(
            u_embed=e, u_bert=b, u_rouge=r,
            u_final=final, preserved=(final >= self.tau),
        )

    # ---------- batch helper (efficient when using Sentence-BERT) ----------

    def u_embed_batch(self, raws: List[str], sans: List[str]) -> List[float]:
        if len(raws) != len(sans):
            raise ValueError("raws and sans must have the same length")
        if self._embedder is None:
            return [self._jaccard(a, b) for a, b in zip(raws, sans)]
        import numpy as np
        all_embs = self._embedder.encode(
            raws + sans, convert_to_numpy=True, normalize_embeddings=True
        )
        n = len(raws)
        raw_embs, san_embs = all_embs[:n], all_embs[n:]
        return [float(np.dot(raw_embs[i], san_embs[i])) for i in range(n)]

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
