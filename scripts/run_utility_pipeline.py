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

Sanitizer = Callable[[TestCase], str]


# ==================================================================
#  Sanitizers (MOCKS — swap with Bilgehan/Erkam's real one when ready)
# ==================================================================

def build_prompt(idea: str, question: str) -> str:
    return f"IDEA: {idea}\nQUESTION: {question}"


def sanitizer_identity(case: TestCase) -> str:
    """Pass-through. Sanity check: U_final should be ~1.0."""
    return build_prompt(case.idea, case.question)


def sanitizer_garbage(case: TestCase) -> str:
    """Unrelated text. Sanity check: U_final should be ~0.0."""
    del case
    return build_prompt(
        "The morning breeze carried the scent of saltwater across the "
        "empty harbor, where a lone fisherman mended his nets in silence.",
        "What is the capital of Peru?",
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


def sanitizer_realistic(case: TestCase) -> str:
    """Rule-based generalization — simulates what Bilgehan/Erkam's LLM
    sanitizer will eventually do, producing middle-of-the-road U_final."""
    import re
    sanitized = case.idea
    for specific, generic in _REALISTIC_REPLACEMENTS.items():
        sanitized = re.sub(re.escape(specific), generic, sanitized, flags=re.IGNORECASE)
    return build_prompt(sanitized, case.question)


def make_sanitizer_local_llm(
    endpoint: str = "http://localhost:5174/sanitize",
    ollama_url: str = "http://localhost:11434",
    model: str = "gemma4:e4b",
    temperature: float = 0.2,
    timeout: float = 300.0,
)-> Sanitizer:
    """Calls Bilgehan/Erkam's Flask sanitizer (src/sanitizer.py).

    The endpoint streams NDJSON with {"chunk": "..."} lines and a final
    {"done": true}. We accumulate chunks into a single string and return
    it shaped as "IDEA: {sanitized}\\nQUESTION: {question}" so downstream
    scoring is comparable to the other sanitizers.
    """
    import json
    import httpx

    def _sanitize(case: TestCase) -> str:
        with httpx.stream(
            "POST",
            endpoint,
            json={
                "idea": case.idea,
                "ollama_url": ollama_url,
                "model": model,
                "temperature": temperature,
            },
            timeout=timeout,
        ) as resp:
            resp.raise_for_status()
            parts = []
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in obj:
                    raise RuntimeError(f"sanitizer error: {obj['error']}")
                chunk = obj.get("chunk")
                if chunk:
                    parts.append(chunk)
                if obj.get("done"):
                    break
        sanitized_idea = "".join(parts).strip()
        return build_prompt(sanitized_idea, case.question)

    return _sanitize


def load_precomputed_sanitized_prompts(path: str) -> Dict[str, str]:
    """Load per-case sanitized prompts from JSON.

    Accepted row formats:
      - {"id": "...", "sanitized_prompt": "IDEA: ...\\nQUESTION: ..."}
      - {"id": "...", "sanitized_idea": "...", "sanitized_question": "..."}
    """
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    prompts: Dict[str, str] = {}
    for row in rows:
        case_id = row["id"]
        if case_id in prompts:
            raise ValueError(f"Duplicate sanitized prompt id in {path}: {case_id}")

        if row.get("sanitized_prompt"):
            prompt = row["sanitized_prompt"]
        elif row.get("sanitized_idea"):
            prompt = build_prompt(
                row["sanitized_idea"],
                row.get("sanitized_question") or row.get("question", ""),
            )
        else:
            raise ValueError(
                f"Row for case {case_id!r} in {path} is missing sanitized content"
            )
        prompts[case_id] = prompt
    return prompts


def make_sanitizer_precomputed(path: str) -> Sanitizer:
    prompts = load_precomputed_sanitized_prompts(path)

    def _sanitize(case: TestCase) -> str:
        try:
            return prompts[case.id]
        except KeyError as exc:
            raise KeyError(
                f"Case {case.id!r} missing from precomputed sanitized file {path}"
            ) from exc

    return _sanitize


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
    sanitizer: Sanitizer,
    llm: LLMClient,
    scorer: UtilityScorer,
    incremental_path: str | None = None,
) -> List[RunResult]:
    """Run a sanitizer over the dataset.

    If `incremental_path` is given, append each case to that CSV as it
    completes, so a Ctrl-C / kill leaves valid partial results behind.
    Cases already present in the CSV (matched by case_id) are skipped,
    enabling resume-on-restart for the same sanitizer + path.
    """
    import os

    done_ids: set[str] = set()
    if incremental_path and os.path.exists(incremental_path):
        try:
            with open(incremental_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if row:
                        done_ids.add(row[0])
            if done_ids:
                print(f"  [resume] skipping {len(done_ids)} cases already in {incremental_path}")
        except Exception as exc:
            print(f"  [resume] could not read {incremental_path}: {exc}")

    if incremental_path and not os.path.exists(incremental_path):
        with open(incremental_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "case_id", "u_embed", "u_bert", "u_rouge", "u_final", "preserved",
                "p_raw", "p_san", "r_raw", "r_san",
            ])

    results: List[RunResult] = []
    for case in dataset:
        if case.id in done_ids:
            continue
        p_raw = build_prompt(case.idea, case.question)
        p_san = sanitizer(case)
        r_raw = llm.query(p_raw)
        r_san = llm.query(p_san)
        util = scorer.score(r_raw, r_san)
        result = RunResult(
            case_id=case.id, p_raw=p_raw, p_san=p_san,
            r_raw=r_raw, r_san=r_san, utility=util,
        )
        results.append(result)
        if incremental_path:
            with open(incremental_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    result.case_id, round(util.u_embed, 4), round(util.u_bert, 4),
                    round(util.u_rouge, 4), round(util.u_final, 4), util.preserved,
                    result.p_raw, result.p_san, result.r_raw, result.r_san,
                ])
            print(f"  [{case.id}] U_final={util.u_final:.4f} preserved={util.preserved}", flush=True)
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
    if kind == "ollama":
        from app.services.llm.ollama_client import OllamaLLM
        return OllamaLLM(model=model or "llama3.2:3b")
    raise ValueError(f"Unknown LLM kind: {kind}")


# ==================================================================
#  CLI
# ==================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Utility evaluation pipeline.")
    ap.add_argument("--data", nargs="+", default=["data/anil.json"],
                    help="One or more JSON files with TestCase arrays.")
    ap.add_argument("--llm", choices=["mock", "openai", "ollama"], default="mock",
                    help="Target LLM backend.")
    ap.add_argument("--use-local-sanitizer", action="store_true",
                    help="Include Bilgehan/Erkam's local LLM sanitizer via "
                         "http://localhost:5174/sanitize (requires the Flask "
                         "backend + Ollama to be running).")
    ap.add_argument("--san-model", default="gemma4:e4b",
                    help="Ollama model used by the local sanitizer.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional cap on number of test cases (for smoke runs).")
    ap.add_argument("--sanitizers", nargs="+",
                    choices=["identity", "garbage", "realistic", "local_llm", "manual_curated"],
                    default=None,
                    help="Subset of sanitizers to run. Default = all four "
                         "(plus local_llm / manual_curated when configured).")
    ap.add_argument("--llm-model", default=None,
                    help="Model name for the chosen LLM (e.g. gpt-4o-mini).")
    ap.add_argument("--precomputed-sanitized", default=None,
                    help="JSON file containing curated sanitized prompts "
                         "(adds the manual_curated sanitizer case).")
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
    if args.limit is not None:
        dataset = dataset[: args.limit]
    llm = build_llm(args.llm, args.llm_model)
    scorer = UtilityScorer(tau=args.tau, use_real_metrics=not args.no_real_metrics)

    print("=" * 72)
    print(f"  Utility pipeline — LLM={args.llm}  N={len(dataset)}  tau={args.tau}")
    print("=" * 72)

    all_runs = [
        ("identity",  "identity  (expect U_final ~1.0)",   sanitizer_identity),
        ("garbage",   "garbage   (expect U_final ~0.0)",   sanitizer_garbage),
        ("realistic", "realistic (expect middle U_final)", sanitizer_realistic),
    ]
    if args.use_local_sanitizer:
        all_runs.append((
            "local_llm",
            "local_llm (Bilgehan/Erkam's Flask sanitizer)",
            make_sanitizer_local_llm(model=args.san_model),
        ))
    if args.precomputed_sanitized:
        all_runs.append((
            "manual_curated",
            "manual_curated (precomputed sanitized prompts)",
            make_sanitizer_precomputed(args.precomputed_sanitized),
        ))

    if args.sanitizers:
        wanted = set(args.sanitizers)
        if "manual_curated" in wanted and not args.precomputed_sanitized:
            raise SystemExit(
                "--sanitizers manual_curated requires --precomputed-sanitized PATH"
            )
        if "local_llm" in wanted and not args.use_local_sanitizer:
            raise SystemExit(
                "--sanitizers local_llm requires --use-local-sanitizer"
            )
        runs = [(k, lbl, fn) for (k, lbl, fn) in all_runs if k in wanted]
    else:
        runs = all_runs

    import csv as _csv  # ensure csv module is in scope
    for key, label, san in runs:
        out_path = args.out.replace(".csv", f"_{key}.csv")
        print(f"\n[sanitizer: {label}]  -> {out_path}")
        results = run_pipeline(dataset, san, llm, scorer, incremental_path=out_path)
        # Re-read the full CSV (may include resumed-from rows) for the summary
        all_finals = []
        all_preserved = 0
        all_embeds = []
        all_berts = []
        all_rouges = []
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                reader = _csv.DictReader(f)
                for row in reader:
                    all_embeds.append(float(row["u_embed"]))
                    all_berts.append(float(row["u_bert"]))
                    all_rouges.append(float(row["u_rouge"]))
                    final = float(row["u_final"])
                    all_finals.append(final)
                    if row["preserved"].strip().lower() == "true":
                        all_preserved += 1
        except Exception as exc:
            print(f"  [warn] could not re-read {out_path} for summary: {exc}")

        n = len(all_finals)
        if n:
            mean = lambda xs: round(sum(xs) / len(xs), 4)
            upr = round(all_preserved / n, 4)
            print(f"  N={n}  U_final mean={mean(all_finals)}  "
                  f"UPR={upr*100:.0f}%  "
                  f"(U_embed={mean(all_embeds)}, "
                  f"U_bert={mean(all_berts)}, "
                  f"U_rouge={mean(all_rouges)})")
        print(f"  [csv] {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
