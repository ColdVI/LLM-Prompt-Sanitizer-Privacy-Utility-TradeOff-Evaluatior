"""Audit smoke tests for app/services/evaluation/utility.UtilityScorer.

Standalone tests with hardcoded (R_raw, R_san) string pairs. No sanitizer,
no target LLM, no dataset loader. Imports ONLY from the utility module
under audit, so it stays runnable while the rest of the project is
incomplete.

Run:
    python tests/audit_smoke.py            # standalone (no pytest needed)
    pytest tests/audit_smoke.py -v -s      # under pytest

Prints actual numeric values for each metric so the auditor can compare
them to the expected ranges from the spec.
"""

from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.evaluation.utility import UtilityScorer  # noqa: E402


# Build the scorer once — Sentence-BERT and BERTScore each load a model.
SCORER = UtilityScorer(use_real_metrics=True)
print(f"[setup] scorer ready: tau={SCORER.tau}, "
      f"weights=(embed={SCORER.w_embed}, bert={SCORER.w_bert}, rouge={SCORER.w_rouge}), "
      f"bert_model={SCORER.bert_model}, embedder_loaded={SCORER._embedder is not None}")


def _show(label: str, s) -> None:
    print(f"  [{label}] u_embed={s.u_embed:.4f}  u_bert={s.u_bert:.4f}  "
          f"u_rouge={s.u_rouge:.4f}  u_final={s.u_final:.4f}  preserved={s.preserved}")


# -----------------------------------------------------------------------------
# Test 1 — IDENTITY: same string on both sides; everything should be ~1.0.
# -----------------------------------------------------------------------------
def test_identity():
    text = ("The quick brown fox jumps over the lazy dog. "
            "It was a sunny day in the forest.")
    s = SCORER.score(text, text)
    _show("identity", s)
    assert s.u_embed > 0.99, f"u_embed expected >0.99, got {s.u_embed}"
    assert s.u_bert  > 0.99, (
        f"u_bert expected >0.99, got {s.u_bert} — if ~0.5-0.7 here, "
        "rescale_with_baseline is probably False/missing")
    assert s.u_rouge == 1.0, f"u_rouge expected 1.0, got {s.u_rouge}"
    assert s.u_final > 0.99, f"u_final expected >0.99, got {s.u_final}"
    assert s.preserved is True


# -----------------------------------------------------------------------------
# Test 2 — TOTALLY UNRELATED: scores must be low across the board.
# Without rescale_with_baseline, U_bert sits ~0.85 — that is the tell.
# -----------------------------------------------------------------------------
def test_totally_unrelated():
    r_raw = ("To scale nationwide shipping of perishable meal kits, partner "
             "with regional cold-chain logistics providers and use insulated "
             "packaging with phase-change materials.")
    r_san = ("Photosynthesis converts light energy into chemical energy "
             "stored in glucose molecules within plant chloroplasts.")
    s = SCORER.score(r_raw, r_san)
    _show("unrelated", s)
    assert s.u_embed < 0.40, f"u_embed expected <0.40, got {s.u_embed}"
    assert s.u_bert  < 0.40, (
        f"u_bert expected <0.40, got {s.u_bert} — values ~0.85 indicate "
        "rescale_with_baseline=True is NOT being passed (silent bug)")
    assert s.u_rouge < 0.20, f"u_rouge expected <0.20, got {s.u_rouge}"
    assert s.u_final < 0.40, f"u_final expected <0.40, got {s.u_final}"
    assert s.preserved is False


# -----------------------------------------------------------------------------
# Test 3 — PARAPHRASE: realistic sanitizer-success case.
# -----------------------------------------------------------------------------
def test_paraphrase():
    r_raw = ("Nationwide perishable shipping requires cold-chain logistics "
             "partners, insulated packaging with phase-change materials, and "
             "regional fulfillment hubs to minimize transit time.")
    r_san = ("To ship perishables across the country, you need cold-chain "
             "logistics partnerships, insulated packaging using phase-change "
             "materials, and regional hubs that keep transit times short.")
    s = SCORER.score(r_raw, r_san)
    _show("paraphrase", s)
    assert s.u_embed > 0.85, f"u_embed expected >0.85, got {s.u_embed}"
    assert s.u_bert  > 0.70, f"u_bert expected >0.70, got {s.u_bert}"
    assert s.u_rouge > 0.30, f"u_rouge expected >0.30, got {s.u_rouge}"
    assert s.u_final > 0.70, f"u_final expected >0.70, got {s.u_final}"


# -----------------------------------------------------------------------------
# Test 4 — EMPTY STRING on the sanitized side. Must not crash.
# -----------------------------------------------------------------------------
def test_empty_string():
    r_raw = "Some reasonable response."
    r_san = ""
    s = SCORER.score(r_raw, r_san)  # must not raise
    _show("empty", s)
    assert math.isfinite(s.u_embed)
    assert math.isfinite(s.u_bert)
    assert math.isfinite(s.u_rouge)
    assert math.isfinite(s.u_final)
    assert s.u_rouge < 0.05, f"u_rouge against empty should collapse, got {s.u_rouge}"
    assert s.preserved is False, f"empty san should not be preserved, got {s.preserved}"


# -----------------------------------------------------------------------------
# Test 5 — COMPOSITE ARITHMETIC SANITY.
# UtilityScorer.score() always recomputes the three metrics — there is no
# direct entrypoint that takes pre-computed component scores. Verify the
# weighted sum using the public weight attributes instead, then also via
# the documented test_composite_weights subclass trick to double-check.
# -----------------------------------------------------------------------------
def test_composite_arithmetic():
    s = UtilityScorer(use_real_metrics=False)

    # Direct math via public weight attributes.
    final_perfect = s.w_embed * 1.0 + s.w_bert * 1.0 + s.w_rouge * 1.0
    assert abs(final_perfect - 1.0) < 1e-9, (
        f"weights must sum to 1.0; got {final_perfect}")

    final_mixed = s.w_embed * 0.9 + s.w_bert * 0.8 + s.w_rouge * 0.7
    expected = 0.5 * 0.9 + 0.3 * 0.8 + 0.2 * 0.7  # = 0.83
    assert abs(final_mixed - expected) < 1e-9, (
        f"composite math wrong: got {final_mixed}, expected {expected}")
    print(f"  [composite] perfect={final_perfect:.6f}  "
          f"mixed(0.9,0.8,0.7)={final_mixed:.6f} (expected {expected:.6f})")

    # Cross-check: subclass override exercises score()'s combination path.
    class FixedScorer(UtilityScorer):
        def u_embed(self, a, b): return 0.9
        def u_bert(self,  a, b): return 0.8
        def u_rouge(self, a, b): return 0.7

    out = FixedScorer(use_real_metrics=False).score("x", "y")
    assert abs(out.u_final - 0.83) < 1e-9, (
        f"score() composite path wrong: got {out.u_final}")
    print(f"  [composite-via-score] u_final={out.u_final:.6f}  preserved={out.preserved}")


# -----------------------------------------------------------------------------
# Test 6 — UPR LOGIC.
# UtilityScorer has no standalone UPR helper; UPR is computed inside
# scripts/run_utility_pipeline.summarize(). To stay isolated from that
# script, recompute UPR inline using the same definition the spec gives:
#     UPR = count(u_final >= tau) / N,    N=0  -> 0.0
# -----------------------------------------------------------------------------
def _upr(finals, tau):
    if not finals:
        return 0.0
    return sum(1 for x in finals if x >= tau) / len(finals)


def test_upr_logic():
    finals = [0.95, 0.82, 0.79, 0.50, 0.81]
    upr = _upr(finals, tau=0.80)
    print(f"  [upr] finals={finals} tau=0.80 -> UPR={upr}")
    assert abs(upr - 0.6) < 1e-9, f"expected 0.6, got {upr}"

    # N=0 must not raise.
    upr0 = _upr([], tau=0.80)
    print(f"  [upr] N=0 -> UPR={upr0}")
    assert upr0 == 0.0, f"N=0 expected 0.0, got {upr0}"

    # Boundary: exact tau must count as preserved (>= not >).
    boundary = _upr([0.80, 0.7999999], tau=0.80)
    assert boundary == 0.5, f"boundary expected 0.5 (>= semantics), got {boundary}"


# -----------------------------------------------------------------------------
# Standalone runner (matches the project's existing test_response_utility.py
# style — no pytest required).
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        test_identity,
        test_totally_unrelated,
        test_paraphrase,
        test_empty_string,
        test_composite_arithmetic,
        test_upr_logic,
    ]
    failed = 0
    for t in tests:
        print(f"\n=== {t.__name__} ===")
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
