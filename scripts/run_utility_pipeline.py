"""Orchestrator for the utility-evaluation pipeline.

Pipeline per test case:
    1. Build P_raw = "IDEA: {idea}\\nQUESTION: {question}"
    2. Build P_san via sanitize(idea, question)      [sanitizer contract]
    3. Query the target LLM twice  -> R_raw, R_san
    4. Score U_embed / U_bert / U_rouge / U_final
    5. Record preserved? at tau = 0.80

Run:
    python scripts/run_utility_pipeline.py                 # offline, MockLLM
    python scripts/run_utility_pipeline.py --llm openai    # real API (needs key)
    python scripts/run_utility_pipeline.py --data data/anil.json data/bugra.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, Any, List

# Allow running the script directly (adds project root to sys.path)
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.core.models import TestCase, RunResult
from app.services.evaluation.utility import UtilityScorer
from app.services.llm import LLMClient, MockLLM


# ==================================================================
#  Sanitizers (MOCKS — swap with Bilgehan/Erkam's real one when ready)
# ==================================================================

def sanitizer_identity(idea: str, question: str) -> str:
    """Pass-through. Sanity check: U_final should be ~1.0."""
    return f"IDEA: {idea}\nQUESTION: {question}"


def sanitizer_garbage(idea: str, question: str) -> str:
    """Unrelated text. Sanity check: U_final should be ~0.0."""
    return (
        "IDEA: The morning breeze carried the scent of saltwater across the "
        "empty harbor, where a lone fisherman mended his nets in silence.\n"
        "QUESTION: What is the capital of Peru?"
    )


_REALISTIC_REPLACEMENTS = {
    "MQTT":               "IoT protocol",
    "CKKS":               "encryption scheme",
    "federated learning": "distributed machine learning",
    "drone swarm":        "fleet of unmanned vehicles",
    "Ankara":             "a metropolitan region",
    "Istanbul":           "a metropolitan region",
    "Türkiye":            "a country",
    "Bilkent":            "a research institution",
    "wearable":           "personal device",
    "biometric":          "physiological",
    "organic farm":       "agricultural supplier",
    "blockchain":         "distributed ledger",
    "neural network":     "machine learning model",
    "GPT-4":              "large language model",
    "Llama 3":            "large language model",
}


def sanitizer_realistic(idea: str, question: str) -> str:
    """Rule-based generalization — simulates what Bilgehan/Erkam's LLM
    sanitizer will eventually do, producing middle-of-the-road U_final."""
    import re
    sanitized = idea
    for specific, generic in _REALISTIC_REPLACEMENTS.items():
        sanitized = re.sub(re.escape(specific), generic, sanitized, flags=re.IGNORECASE)
    return f"IDEA: {sanitized}\nQUESTION: {question}"


# ==================================================================
#  Dataset loader
# ==================================================================

def load_dataset(paths: List[str]) -> List[TestCase]:
    """Read one or more JSON files, each an array of TestCase objects."""
    cases: List[TestCase] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for row in json.load(f):
                cases.append(TestCase(
                    id=row["id"],
                    idea=row["idea"],
                    question=row["question"],
                    domain=row.get("domain", "generic"),
                ))
    return cases


# ==================================================================
#  Pipeline + aggregation + CSV export
# ==================================================================

def run_pipeline(
    dataset: List[TestCase],
    sanitizer: Callable[[str, str], str],
    llm: LLMClient,
    scorer: UtilityScorer,
) -> List[RunResult]:
    results: List[RunResult] = []
    for case in dataset:
        p_raw = f"IDEA: {case.idea}\nQUESTION: {case.question}"
        p_san = sanitizer(case.idea, case.question)
        r_raw = llm.query(p_raw)
        r_san = llm.query(p_san)
        util = scorer.score(r_raw, r_san)
        results.append(RunResult(
            case_id=case.id, p_raw=p_raw, p_san=p_san,
            r_raw=r_raw, r_san=r_san, utility=util,
        ))
    return results


def summarize(results: List[RunResult]) -> Dict[str, Any]:
    n = len(results)
    if n == 0:
        return {
            "N": 0,
            "mean_u_embed": 0.0,
            "mean_u_bert": 0.0,
            "mean_u_rouge": 0.0,
            "mean_u_final": 0.0,
            "stdev_u_final": 0.0,
            "UPR": 0.0,
            "preserved_count": 0,
        }
    finals = [r.utility.u_final for r in results]
    preserved = sum(1 for r in results if r.utility.preserved)
    return {
        "N":               n,
        "mean_u_embed":    round(statistics.mean(r.utility.u_embed for r in results), 4),
        "mean_u_bert":     round(statistics.mean(r.utility.u_bert  for r in results), 4),
        "mean_u_rouge":    round(statistics.mean(r.utility.u_rouge for r in results), 4),
        "mean_u_final":    round(statistics.mean(finals), 4),
        "stdev_u_final":   round(statistics.pstdev(finals), 4) if n > 1 else 0.0,
        "UPR":             round(preserved / n, 4),
        "preserved_count": preserved,
    }


def export_csv(results: List[RunResult], path: str) -> None:
    """One row per case, all component scores — for joining with Buğra's
    privacy table in the final report."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id", "u_embed", "u_bert", "u_rouge", "u_final", "preserved",
            "p_raw", "p_san", "r_raw", "r_san",
        ])
        for r in results:
            u = r.utility
            writer.writerow([
                r.case_id, round(u.u_embed, 4), round(u.u_bert, 4),
                round(u.u_rouge, 4), round(u.u_final, 4), u.preserved,
                r.p_raw, r.p_san, r.r_raw, r.r_san,
            ])


# ==================================================================
#  LLM selection
# ==================================================================

def build_llm(kind: str, model: str | None):
    if kind == "mock":
        return MockLLM(seed=42)
    if kind == "openai":
        from app.services.llm.openai_client import OpenAILLM
        return OpenAILLM(model=model or "gpt-4o-mini")
    raise ValueError(f"Unknown LLM kind: {kind}")


# ==================================================================
#  CLI
# ==================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Utility evaluation pipeline.")
    ap.add_argument("--data", nargs="+", default=["data/anil.json"],
                    help="One or more JSON files with TestCase arrays.")
    ap.add_argument("--llm", choices=["mock", "openai"], default="mock",
                    help="Target LLM backend.")
    ap.add_argument("--llm-model", default=None,
                    help="Model name for the chosen LLM (e.g. gpt-4o-mini).")
    ap.add_argument("--tau", type=float, default=0.80,
                    help="Preservation threshold.")
    ap.add_argument("--out", default="utility_results.csv",
                    help="Per-case CSV output path.")
    ap.add_argument("--no-real-metrics", action="store_true",
                    help="Use approximate pure-python fallbacks instead of the "
                         "spec-compliant metric libraries.")
    args = ap.parse_args()

    # Optional: load .env so OPENAI_API_KEY can live in a file, not shell.
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    dataset = load_dataset(args.data)
    llm = build_llm(args.llm, args.llm_model)
    scorer = UtilityScorer(tau=args.tau, use_real_metrics=not args.no_real_metrics)

    print("=" * 72)
    print(f"  Utility pipeline — LLM={args.llm}  N={len(dataset)}  tau={args.tau}")
    print("=" * 72)

    for label, san in [
        ("identity  (expect U_final ~1.0)",      sanitizer_identity),
        ("garbage   (expect U_final ~0.0)",      sanitizer_garbage),
        ("realistic (expect middle U_final)",    sanitizer_realistic),
    ]:
        results = run_pipeline(dataset, san, llm, scorer)
        stats = summarize(results)
        print(f"\n[sanitizer: {label}]")
        print(f"  N={stats['N']}  U_final mean={stats['mean_u_final']}  "
              f"UPR={stats['UPR']*100:.0f}%  "
              f"(U_embed={stats['mean_u_embed']}, "
              f"U_bert={stats['mean_u_bert']}, "
              f"U_rouge={stats['mean_u_rouge']})")

        out_path = args.out.replace(".csv", f"_{label.split()[0]}.csv")
        export_csv(results, out_path)
        print(f"  [csv] wrote {out_path}")

    print("\nDone. Swap the mock sanitizers with Bilgehan/Erkam's real one when ready.")


if __name__ == "__main__":
    main()
