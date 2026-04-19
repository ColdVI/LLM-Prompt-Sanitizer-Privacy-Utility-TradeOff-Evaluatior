"""
Utility Evaluation Pipeline — Anıl & Perhat's module
CS475 / Team 12 — Evaluating the Privacy-Utility Trade-off of a Local LLM Prompt Sanitizer

This module consumes (idea, question, sanitized_prompt) triples, queries a target
LLM twice (once with the raw prompt, once with the sanitized prompt), and scores
the similarity of the two responses to produce a composite utility score U_final.

It is designed to run end-to-end WITHOUT Bilgehan/Erkam's sanitizer or Buğra's
privacy evaluator being done, by using mock sanitizers and a mock LLM.

Run it with:
    python utility_pipeline.py
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Callable, List, Dict, Any
import json
import os
import random
import statistics

# ------------------------------------------------------------------
#  CONTRACTS (what everyone on the team is agreeing to)
# ------------------------------------------------------------------
# Sanitizer signature — Bilgehan / Erkam will implement this.
#   sanitize(idea: str, question: str) -> str        # returns sanitized prompt
#
# Target LLM signature — we (Anıl & Perhat) own this.
#   query(prompt: str) -> str                         # returns the LLM's response
#
# Utility scorer signature — we own this.
#   score(r_raw: str, r_san: str) -> UtilityScore     # composite + components
# ------------------------------------------------------------------


# ==================================================================
#  1. DATA STRUCTURES
# ==================================================================

@dataclass
class TestCase:
    """One row of the dataset: a proprietary idea + a question about it."""
    id: str
    idea: str
    question: str
    domain: str = "generic"

@dataclass
class UtilityScore:
    """Output of the utility scorer for a single test case."""
    u_embed: float          # Sentence-BERT cosine similarity       — weight 0.5
    u_bert:  float          # BERTScore F1                          — weight 0.3
    u_rouge: float          # ROUGE-L F1                            — weight 0.2
    u_final: float          # composite, weighted average           — report this
    preserved: bool         # True iff u_final >= tau (0.80)

@dataclass
class RunResult:
    """Everything we captured from a single run on one TestCase."""
    case_id:     str
    p_raw:       str
    p_san:       str
    r_raw:       str
    r_san:       str
    utility:     UtilityScore


# ==================================================================
#  2. MOCK SANITIZERS — stand-ins while Bilgehan/Erkam work
# ==================================================================

def sanitizer_identity(idea: str, question: str) -> str:
    """Returns the prompt unchanged. Sanity check — U_final should be ~1.0."""
    return f"IDEA: {idea}\nQUESTION: {question}"


def sanitizer_garbage(idea: str, question: str) -> str:
    """Returns unrelated text. Sanity check — U_final should be ~0.0."""
    return (
        "IDEA: The morning breeze carried the scent of saltwater across the "
        "empty harbor, where a lone fisherman mended his nets in silence.\n"
        "QUESTION: What is the capital of Peru?"
    )


# A tiny hand-written generalization dictionary to fake what the real sanitizer does.
# Bilgehan/Erkam will replace this with a real local LLM later.
_REALISTIC_REPLACEMENTS = {
    # specific -> generic
    "MQTT":              "IoT protocol",
    "CKKS":              "encryption scheme",
    "federated learning": "distributed machine learning",
    "drone swarm":       "fleet of unmanned vehicles",
    "Ankara":            "a metropolitan region",
    "Istanbul":          "a metropolitan region",
    "Bilkent":           "a research institution",
    "wearable":          "personal device",
    "biometric":         "physiological",
    "organic farm":      "agricultural supplier",
    "blockchain":        "distributed ledger",
    "neural network":    "machine learning model",
    "GPT-4":             "large language model",
    "Llama 3":           "large language model",
}

def sanitizer_realistic(idea: str, question: str) -> str:
    """
    Cheap rule-based generalization. NOT the real deal, but produces a
    realistic middle-of-the-road U_final for pipeline testing.
    """
    sanitized = idea
    for specific, generic in _REALISTIC_REPLACEMENTS.items():
        # case-insensitive replace
        import re
        sanitized = re.sub(re.escape(specific), generic, sanitized, flags=re.IGNORECASE)
    return f"IDEA: {sanitized}\nQUESTION: {question}"


# ==================================================================
#  3. TARGET LLM WRAPPERS
# ==================================================================

class MockLLM:
    """
    Context-aware mock LLM for offline testing. Produces thematically linked
    responses based on keywords in the prompt. Deterministic PER-PROMPT: the
    same prompt always returns the same response, so tests are reproducible
    and the identity-sanitizer sanity check (R_raw == R_san) holds.
    """
    def __init__(self, seed: int = 42):
        self.seed = seed

    def query(self, prompt: str) -> str:
        p = prompt.lower()

        # Detect theme in the prompt and give a thematic answer.
        themes = {
            "logistic":  "For logistics scaling, focus on regional warehouses, cold-chain partners, and dynamic routing. Build redundancy into your cold-chain to handle spoilage incidents, and negotiate long-term contracts with last-mile carriers to keep costs predictable.",
            "market":    "For go-to-market, identify a beachhead segment, run small paid-acquisition pilots, and invest in a referral loop. Measure CAC and LTV early and iterate on pricing until you find a repeatable funnel.",
            "scal":      "To scale, invest in horizontal infrastructure early — queues, caches, and stateless services. Monitor P99 latency, not averages. Load test before launches, and budget for a dedicated reliability engineer.",
            "privacy":   "For privacy, apply data minimization, encrypt at rest and in transit, and audit access regularly. Publish a clear data retention policy, and involve a legal reviewer when touching regulated data.",
            "health":    "For a health-focused product, compliance with HIPAA or GDPR is critical. Partner with a regulated cloud provider, and establish an ethics review board early.",
            "food":      "For food delivery, logistics and freshness drive retention. Invest in sustainable packaging, and source seasonally to control costs.",
            "customer":  "Talk to at least 50 prospective users before building. Identify the three most painful problems, prioritize them, and ship a narrow MVP.",
        }

        hits = [answer for key, answer in themes.items() if key in p]
        if not hits:
            return ("Start by clearly defining the problem and the target user. "
                    "Validate with customer interviews, build a minimum viable product, "
                    "and iterate based on usage data. Measure what matters and cut what doesn't.")

        # Primary theme + deterministic per-prompt tag (hash-based, NOT stateful RNG).
        # This preserves reproducibility AND still gives slight variation across different prompts.
        primary = hits[0]
        tags = [" Track weekly cohorts.", " Revisit assumptions quarterly.",
                " Favor simple metrics.", ""]
        tag_idx = (hash(prompt) + self.seed) % len(tags)
        return primary + tags[tag_idx]


class OpenAILLM:
    """
    Real LLM wrapper. Only used when you have an API key.
    Install with: pip install openai
    """
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None,
                 temperature: float = 0.0):
        from openai import OpenAI   # local import so the file runs without the package
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature

    def query(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,  # <-- zero temperature reduces LLM non-determinism
            max_tokens=500,
        )
        return resp.choices[0].message.content or ""


# ==================================================================
#  4. THE THREE UTILITY METRICS
# ==================================================================

class UtilityScorer:
    """
    Implements the composite utility metric:
        U_final = 0.5 * U_embed + 0.3 * U_bert + 0.2 * U_rouge

    Uses lightweight lazy imports so the file can be partially used even if
    some dependencies are missing. In "fallback mode" it uses pure-python
    approximations that are less accurate but let the pipeline run.
    """

    def __init__(self, tau: float = 0.80, use_real_metrics: bool = True):
        self.tau = tau
        self.use_real_metrics = use_real_metrics
        self._embedder = None
        self._bertscorer_ready = False

        if use_real_metrics:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                print(f"[UtilityScorer] Could not load Sentence-BERT: {e}")
                print("[UtilityScorer] Falling back to token-overlap approximation for U_embed.")
                self.use_real_metrics = False

    # ---- U_embed ---------------------------------------------------
    def u_embed(self, r_raw: str, r_san: str) -> float:
        if self._embedder is None:
            # Fallback: Jaccard similarity on bag-of-words (coarse proxy)
            a = set(r_raw.lower().split())
            b = set(r_san.lower().split())
            return len(a & b) / max(len(a | b), 1)
        import numpy as np
        embs = self._embedder.encode([r_raw, r_san], convert_to_numpy=True,
                                     normalize_embeddings=True)
        # cosine = dot(product) when both are L2-normalized
        return float(np.dot(embs[0], embs[1]))

    # ---- U_bert ----------------------------------------------------
    def u_bert(self, r_raw: str, r_san: str) -> float:
        if not self.use_real_metrics:
            # Fallback: unigram F1 (very rough)
            return self._unigram_f1(r_raw, r_san)
        try:
            from bert_score import score as bert_score_fn
            P, R, F1 = bert_score_fn(
                [r_san], [r_raw], lang="en",
                model_type="distilbert-base-uncased",   # small and fast
                verbose=False, batch_size=1,
            )
            return float(F1[0])
        except Exception as e:
            # bert_score isn't installed or failed: fall back silently
            return self._unigram_f1(r_raw, r_san)

    # ---- U_rouge ---------------------------------------------------
    def u_rouge(self, r_raw: str, r_san: str) -> float:
        if not self.use_real_metrics:
            return self._lcs_f1(r_raw, r_san)
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            s = scorer.score(r_raw, r_san)["rougeL"]
            return float(s.fmeasure)
        except Exception:
            return self._lcs_f1(r_raw, r_san)

    # ---- composite -------------------------------------------------
    def score(self, r_raw: str, r_san: str) -> UtilityScore:
        e = self.u_embed(r_raw, r_san)
        b = self.u_bert(r_raw, r_san)
        r = self.u_rouge(r_raw, r_san)
        final = 0.5 * e + 0.3 * b + 0.2 * r
        return UtilityScore(
            u_embed=e, u_bert=b, u_rouge=r,
            u_final=final, preserved=(final >= self.tau),
        )

    # ---- fallback helpers (pure python, used only if libs missing) -
    @staticmethod
    def _unigram_f1(a: str, b: str) -> float:
        ta = a.lower().split(); tb = b.lower().split()
        if not ta or not tb:
            return 0.0
        common = set(ta) & set(tb)
        p = len(common) / len(set(tb))
        r = len(common) / len(set(ta))
        return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)

    @staticmethod
    def _lcs_f1(a: str, b: str) -> float:
        ta = a.lower().split(); tb = b.lower().split()
        if not ta or not tb:
            return 0.0
        # classic O(n*m) LCS length
        n, m = len(ta), len(tb)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i][j] = dp[i-1][j-1] + 1 if ta[i-1] == tb[j-1] else max(dp[i-1][j], dp[i][j-1])
        lcs = dp[n][m]
        p = lcs / m; r = lcs / n
        return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


# ==================================================================
#  5. THE ORCHESTRATOR
# ==================================================================

def run_pipeline(
    dataset: List[TestCase],
    sanitizer: Callable[[str, str], str],
    llm,
    scorer: UtilityScorer,
) -> List[RunResult]:
    """
    For each test case:
      1. build P_raw      (control prompt)
      2. build P_san      (sanitized prompt via `sanitizer`)
      3. query LLM twice to get R_raw and R_san
      4. score R_raw vs R_san
    """
    results: List[RunResult] = []
    for case in dataset:
        p_raw = f"IDEA: {case.idea}\nQUESTION: {case.question}"
        p_san = sanitizer(case.idea, case.question)

        r_raw = llm.query(p_raw)
        r_san = llm.query(p_san)

        util  = scorer.score(r_raw, r_san)
        results.append(RunResult(
            case_id=case.id, p_raw=p_raw, p_san=p_san,
            r_raw=r_raw, r_san=r_san, utility=util,
        ))
    return results


def summarize(results: List[RunResult]) -> Dict[str, Any]:
    """Aggregate stats across all test cases — what you put in the final report."""
    n = len(results)
    finals = [r.utility.u_final for r in results]
    preserved = sum(1 for r in results if r.utility.preserved)
    return {
        "N":                  n,
        "mean_u_embed":       round(statistics.mean(r.utility.u_embed for r in results), 4),
        "mean_u_bert":        round(statistics.mean(r.utility.u_bert  for r in results), 4),
        "mean_u_rouge":       round(statistics.mean(r.utility.u_rouge for r in results), 4),
        "mean_u_final":       round(statistics.mean(finals), 4),
        "stdev_u_final":      round(statistics.pstdev(finals), 4) if n > 1 else 0.0,
        "UPR":                round(preserved / n, 4) if n > 0 else 0.0,
        "preserved_count":    preserved,
    }


# ==================================================================
#  6. MINI DATASET + DEMO — runs without any API key
# ==================================================================

SAMPLE_DATASET = [
    TestCase(
        id="food-01",
        idea=("A subscription meal delivery service that deeply integrates with "
              "wearable health tech. By analyzing biometric data and fitness routines, "
              "we generate personalized weekly recipes. We partner with local organic "
              "farms in Ankara to ensure fresh ingredients."),
        question="How can we scale logistics to handle nationwide shipping of perishables?",
        domain="food",
    ),
    TestCase(
        id="agri-01",
        idea=("A federated learning platform for autonomous drone swarms using "
              "MQTT-based gradient aggregation for agricultural monitoring over "
              "large farm regions in Türkiye."),
        question="What is the best go-to-market strategy for enterprise customers?",
        domain="agriculture",
    ),
    TestCase(
        id="health-01",
        idea=("A privacy-preserving diagnostic platform using CKKS homomorphic "
              "encryption to let hospitals share patient genome data for rare-disease "
              "discovery without revealing individual records."),
        question="How do we scale the compute infrastructure to support 100 hospitals?",
        domain="health",
    ),
]


def demo():
    """Run the whole pipeline against the three mock sanitizers and print results."""
    llm    = MockLLM(seed=42)
    scorer = UtilityScorer(tau=0.80, use_real_metrics=True)

    print("\n" + "="*72)
    print("  Utility Evaluation Pipeline — self-contained demo")
    print("  (no API key required — uses MockLLM)")
    print("="*72)

    for label, san in [
        ("identity  (should score ~1.0)",  sanitizer_identity),
        ("garbage   (should score ~0.0)",  sanitizer_garbage),
        ("realistic (should score in between)", sanitizer_realistic),
    ]:
        results = run_pipeline(SAMPLE_DATASET, san, llm, scorer)
        stats   = summarize(results)
        print(f"\n— Sanitizer: {label}")
        print(f"  N={stats['N']}  U_final mean={stats['mean_u_final']:.3f}  "
              f"UPR={stats['UPR']*100:.0f}%  "
              f"(U_embed={stats['mean_u_embed']:.3f}, "
              f"U_bert={stats['mean_u_bert']:.3f}, "
              f"U_rouge={stats['mean_u_rouge']:.3f})")

        # show the first result in full for inspection
        r = results[0]
        print(f"  [first case: {r.case_id}]")
        print(f"    P_san preview: {r.p_san[:120]}...")
        print(f"    R_raw preview: {r.r_raw[:120]}...")
        print(f"    R_san preview: {r.r_san[:120]}...")
        print(f"    preserved? {r.utility.preserved}")

    print("\n" + "="*72)
    print("  Done. Drop in the real sanitizer and real LLM when ready.")
    print("="*72 + "\n")


# ==================================================================
#  7. LIGHTWEIGHT SELF-TESTS (no external libs needed)
# ==================================================================

def run_self_tests():
    """
    Minimal unit tests that run without any LLM or heavy ML libs. These verify
    the pipeline is glued together correctly.
    """
    print("\n[self-tests]")
    # Identity scorer in fallback mode
    scorer = UtilityScorer(use_real_metrics=False)

    # 1. identical strings should score ~1
    s = scorer.score("the cat sat on the mat", "the cat sat on the mat")
    assert s.u_final > 0.99, f"identity-score-failed: {s}"
    assert s.preserved,   "identity case should be preserved"
    print(f"  [PASS] identical strings -> U_final = {s.u_final:.3f}")

    # 2. completely different strings should score much lower
    s = scorer.score("the cat sat on the mat", "quantum cryptography uses lattices")
    assert s.u_final < 0.20, f"disjoint-score-failed: {s}"
    assert not s.preserved
    print(f"  [PASS] disjoint strings   -> U_final = {s.u_final:.3f}")

    # 3. composite formula check (hand-computed)
    # force exact component values and verify the aggregate math
    class FixedScorer(UtilityScorer):
        def u_embed(self, a, b): return 1.0
        def u_bert(self,  a, b): return 0.5
        def u_rouge(self, a, b): return 0.0
    fs = FixedScorer(use_real_metrics=False)
    s  = fs.score("x", "y")   # should be 0.5*1.0 + 0.3*0.5 + 0.2*0.0 = 0.65
    assert abs(s.u_final - 0.65) < 1e-9, f"aggregate math wrong: {s.u_final}"
    print(f"  [PASS] weighted aggregate -> U_final = {s.u_final:.3f} (expected 0.650)")

    # 4. pipeline glue: run on the sample dataset with mock LLM
    llm = MockLLM(seed=0)
    results = run_pipeline(SAMPLE_DATASET, sanitizer_identity, llm, scorer)
    assert len(results) == len(SAMPLE_DATASET)
    assert all(r.r_raw == r.r_san for r in results), \
           "identity sanitizer + deterministic mock LLM must give equal responses"
    print(f"  [PASS] pipeline glue with identity sanitizer on {len(results)} cases")

    print("[self-tests] all passed.\n")


if __name__ == "__main__":
    run_self_tests()
    demo()
