"""End-to-end utility evaluation pipeline.

This script matches the current project flow:
1. Read `data/sanitized/merged_sanitized.json`.
2. Generate target-LLM answers for raw prompts.
3. Generate target-LLM answers for sanitized prompts.
4. Join those answers with judge scores and build utility CSV outputs.

Answer generation is resumable. Re-running with the same output paths skips
records already present in the answer JSON files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from llm import build_llm

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "default"


def load_json_array(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise SystemExit(f"Expected a JSON array in {path}")
    return rows


def load_existing_answers(
    path: Path,
    id_field: str,
) -> tuple[list[dict[str, Any]], set[str]]:
    if not path.exists():
        return [], set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
    except json.JSONDecodeError:
        print(f"  [resume] {path} is malformed; starting that output from scratch")
        return [], set()
    if not isinstance(rows, list):
        print(f"  [resume] {path} is not a JSON array; starting from scratch")
        return [], set()
    done = {
        row[id_field]
        for row in rows
        if isinstance(row, dict) and isinstance(row.get(id_field), str)
    }
    return rows, done


def save_json_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def answer_side(
    *,
    dataset: list[dict[str, Any]],
    side: str,
    out_path: Path,
    provider: str,
    model: str | None,
    limit: int | None,
) -> None:
    if side == "raw":
        id_field = "input_id"
        idea_field = "original_idea"
    elif side == "san":
        id_field = "output_id"
        idea_field = "sanitized_idea"
    else:
        raise ValueError(f"Unknown answer side: {side}")

    rows = dataset[:limit] if limit is not None else dataset
    out_path.parent.mkdir(parents=True, exist_ok=True)
    answers, done_ids = load_existing_answers(out_path, id_field)
    if done_ids:
        print(f"  [resume:{side}] {len(done_ids)} existing answers in {out_path}")

    llm = build_llm(provider, model)
    print(
        f"  [llm:{side}] provider={provider} "
        f"model={getattr(llm, 'model', model or '?')} cases={len(rows)}"
    )

    started = time.monotonic()
    already_done = len(done_ids)
    target_new = max(0, len(rows) - already_done)

    for case in rows:
        record_id = case.get(id_field)
        if not isinstance(record_id, str) or not record_id.strip():
            print(f"  [warn:{side}] skipping row with missing {id_field}")
            continue
        if record_id in done_ids:
            continue

        prompt = f"{case.get(idea_field, '')}\n{case.get('original_question', '')}"
        try:
            answer = llm.query(prompt)
        except Exception as exc:
            print(f"  [{side}:{record_id}] ERROR: {exc!r}; rerun later to retry")
            continue

        answers.append(
            {
                id_field: record_id,
                "idea": case.get(idea_field, ""),
                "question": case.get("original_question", ""),
                "answer": answer,
            }
        )
        done_ids.add(record_id)
        save_json_atomic(out_path, answers)

        elapsed = time.monotonic() - started
        n_new = len(done_ids) - already_done
        print(
            f"  [{side}:{record_id}] {len(answer):4d} chars "
            f"({n_new}/{target_new} new; {elapsed:.1f}s elapsed)",
            flush=True,
        )

    print(f"  [ok:{side}] {len(answers)} answers -> {out_path}")


def build_utility_csv(
    *,
    raw_path: Path,
    san_path: Path,
    judge_path: Path,
    out_path: Path,
    summary_out: Path,
    tau: float,
    use_real_metrics: bool,
) -> None:
    from scripts.build_utility_csv import main as build_utility_main

    saved_argv = sys.argv[:]
    sys.argv = [
        "build_utility_csv.py",
        "--raw",
        str(raw_path),
        "--san",
        str(san_path),
        "--judge",
        str(judge_path),
        "--out",
        str(out_path),
        "--summary-out",
        str(summary_out),
        "--tau",
        str(tau),
    ]
    if not use_real_metrics:
        sys.argv.append("--no-real-metrics")
    try:
        build_utility_main()
    finally:
        sys.argv = saved_argv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run target-answer + utility scoring pipeline.")
    parser.add_argument("--data", default="data/sanitized/merged_sanitized.json")
    parser.add_argument("--judge", default="data/judge prompts/answers_struct.csv")
    parser.add_argument("--provider", choices=["gemini"], default="gemini")
    parser.add_argument("--model", default=None, help="Override provider default model.")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test case cap.")
    parser.add_argument("--tau", type=float, default=0.70)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--raw-answers", default=None, help="Raw answer JSON path.")
    parser.add_argument("--san-answers", default=None, help="Sanitized answer JSON path.")
    parser.add_argument(
        "--prefix",
        default=None,
        help="Output prefix. Default: <provider>_<model-or-default>.",
    )
    parser.add_argument(
        "--skip-answer-generation",
        action="store_true",
        help="Only rebuild utility CSV from existing answer files.",
    )
    parser.add_argument(
        "--no-real-metrics",
        action="store_true",
        help="Use lightweight metric fallbacks for scoring smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    judge_path = Path(args.judge)
    results_dir = Path(args.results_dir)

    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}")
    if not judge_path.exists():
        raise SystemExit(f"Judge CSV not found: {judge_path}")

    prefix = args.prefix or f"{args.provider}_{safe_slug(args.model or 'default')}"
    raw_answers = (
        Path(args.raw_answers)
        if args.raw_answers
        else results_dir / f"answers_raw_{prefix}.json"
    )
    san_answers = (
        Path(args.san_answers)
        if args.san_answers
        else results_dir / f"answers_san_{prefix}.json"
    )
    utility_csv = results_dir / f"utility_results_{prefix}.csv"
    summary_csv = results_dir / f"utility_summary_{prefix}.csv"

    print("=" * 72)
    print(f"Utility pipeline: provider={args.provider} model={args.model or '(default)'}")
    print(f"dataset={data_path} judge={judge_path} limit={args.limit} tau={args.tau}")
    print("=" * 72)

    dataset = load_json_array(data_path)
    if not args.skip_answer_generation:
        answer_side(
            dataset=dataset,
            side="raw",
            out_path=raw_answers,
            provider=args.provider,
            model=args.model,
            limit=args.limit,
        )
        answer_side(
            dataset=dataset,
            side="san",
            out_path=san_answers,
            provider=args.provider,
            model=args.model,
            limit=args.limit,
        )
    else:
        print("  [skip] answer generation")

    build_utility_csv(
        raw_path=raw_answers,
        san_path=san_answers,
        judge_path=judge_path,
        out_path=utility_csv,
        summary_out=summary_csv,
        tau=args.tau,
        use_real_metrics=not args.no_real_metrics,
    )

    print("\n[done] utility pipeline complete")
    print(f"  raw answers : {raw_answers}")
    print(f"  san answers : {san_answers}")
    print(f"  utility csv : {utility_csv}")
    print(f"  summary csv : {summary_csv}")


if __name__ == "__main__":
    main()
