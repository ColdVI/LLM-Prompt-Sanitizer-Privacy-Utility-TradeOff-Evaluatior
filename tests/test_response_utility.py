"""Self-tests for the utility-evaluation module.

Runs without any external ML libs (use_real_metrics=False) so CI and
teammates without heavy dependencies can still verify the pipeline glue.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.evaluation.utility import UtilityScorer
from app.services.llm import MockLLM
from app.core.models import TestCase
from scripts.run_utility_pipeline import (
    run_pipeline, sanitizer_identity, sanitizer_garbage, summarize,
)


SAMPLE_CASES = [
    TestCase(id="t-01", idea="A meal delivery service with wearable integration.",
             question="How do we scale logistics nationwide?", domain="food"),
    TestCase(id="t-02", idea="A federated learning platform for drones.",
             question="What is the best go-to-market strategy?", domain="agriculture"),
]


def test_identical_strings_score_one():
    s = UtilityScorer(use_real_metrics=False).score(
        "the cat sat on the mat", "the cat sat on the mat")
    assert s.u_final > 0.99, f"expected ~1.0, got {s.u_final}"
    assert s.preserved


def test_disjoint_strings_score_low():
    s = UtilityScorer(use_real_metrics=False).score(
        "the cat sat on the mat", "quantum cryptography uses lattices")
    assert s.u_final < 0.20, f"expected <0.2, got {s.u_final}"
    assert not s.preserved


def test_composite_weights():
    """U_final = 0.5*U_embed + 0.3*U_bert + 0.2*U_rouge."""
    class FixedScorer(UtilityScorer):
        def u_embed(self, a, b): return 1.0
        def u_bert(self,  a, b): return 0.5
        def u_rouge(self, a, b): return 0.0

    s = FixedScorer(use_real_metrics=False).score("x", "y")
    assert abs(s.u_final - 0.65) < 1e-9


def test_combine_scores_helper():
    scorer = UtilityScorer(use_real_metrics=False)
    assert abs(scorer.combine_scores(1.0, 1.0, 1.0) - 1.0) < 1e-9
    assert abs(scorer.combine_scores(0.9, 0.8, 0.7) - 0.83) < 1e-9


def test_single_blank_response_scores_zero():
    s = UtilityScorer(use_real_metrics=False).score("some useful answer", "")
    assert s.u_embed == 0.0
    assert s.u_bert == 0.0
    assert s.u_rouge == 0.0
    assert s.u_final == 0.0
    assert not s.preserved


def test_invalid_weight_sum_rejected():
    try:
        UtilityScorer(use_real_metrics=False, w_embed=0.5, w_bert=0.3, w_rouge=0.3)
    except ValueError:
        return
    raise AssertionError("expected invalid weights to raise ValueError")


def test_summarize_empty_results_safe():
    stats = summarize([])
    assert stats == {
        "N": 0,
        "mean_u_embed": 0.0,
        "mean_u_bert": 0.0,
        "mean_u_rouge": 0.0,
        "mean_u_final": 0.0,
        "stdev_u_final": 0.0,
        "UPR": 0.0,
        "preserved_count": 0,
    }


def test_identity_sanitizer_preserves_perfectly():
    """With identity sanitizer + deterministic MockLLM, R_raw must equal R_san."""
    scorer = UtilityScorer(use_real_metrics=False)
    results = run_pipeline(SAMPLE_CASES, sanitizer_identity, MockLLM(seed=0), scorer)
    assert len(results) == len(SAMPLE_CASES)
    assert all(r.r_raw == r.r_san for r in results)
    assert all(r.utility.u_final > 0.99 for r in results)


def test_garbage_sanitizer_scores_low():
    scorer = UtilityScorer(use_real_metrics=False)
    results = run_pipeline(SAMPLE_CASES, sanitizer_garbage, MockLLM(seed=0), scorer)
    # garbage prompt defaults to the MockLLM's fallback answer, which
    # should share little with the themed responses from the real prompts.
    assert any(r.utility.u_final < 0.5 for r in results)


if __name__ == "__main__":
    # Allow running without pytest: `python tests/test_response_utility.py`
    import traceback
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"  [FAIL] {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
