"""Run the LLM-as-judge pass on a (raw_answers, san_answers) JSON pair.

Pairs records by stripping the trailing '-san' from output_id to recover
the matching input_id. For each pair, asks the judge LLM to rate
similarity in [0,1]. Writes one CSV row per pair as it's scored, so the
run is interruptible and resumable.

    python scripts/judge_answers.py \\
        --raw  data/answers_raw_gemini.json \\
        --san  data/answers_san_gemini.json \\
        --provider gemini \\
        --out  results/judge_scores_gemini.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.llm import build_llm
from app.services.evaluation.llm_judge import judge_pair

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


CSV_COLUMNS = ["case_id", "u_judge", "raw_answer_chars", "san_answer_chars",
               "judge_raw_response"]


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("case_id"):
                done.add(row["case_id"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Path to answers_raw_<provider>.json")
    ap.add_argument("--san", required=True, help="Path to answers_san_<provider>.json")
    ap.add_argument("--provider", choices=["gemini", "groq", "ollama", "openai", "mock"],
                    required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True, help="Per-case CSV output (resumable).")
    args = ap.parse_args()

    with open(args.raw, "r", encoding="utf-8") as f:
        raw_records = json.load(f)
    with open(args.san, "r", encoding="utf-8") as f:
        san_records = json.load(f)

    raw_by_id = {r["input_id"]: r for r in raw_records if "input_id" in r}
    san_by_id = {r["output_id"]: r for r in san_records if "output_id" in r}

    pairs: list[tuple[str, str, str]] = []  # (case_id, raw_answer, san_answer)
    for output_id, san in san_by_id.items():
        if not output_id.endswith("-san"):
            continue
        case_id = output_id[: -len("-san")]
        raw = raw_by_id.get(case_id)
        if raw is None:
            continue
        pairs.append((case_id, raw.get("answer", ""), san.get("answer", "")))

    if not pairs:
        raise SystemExit("No matching pairs found — check input_id/output_id naming.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(out_path)
    if done:
        print(f"  [resume] {len(done)} pairs already scored in {out_path}")
    if not out_path.exists():
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_COLUMNS)

    judge = build_llm(args.provider, args.model)
    print(f"  [judge] provider={args.provider} model={getattr(judge, 'model', '?')}")

    started = time.monotonic()
    scored_now = 0
    todo = [p for p in pairs if p[0] not in done]
    for case_id, raw_answer, san_answer in pairs:
        if case_id in done:
            continue
        try:
            score, raw_resp = judge_pair(judge, raw_answer, san_answer)
        except Exception as exc:
            print(f"  [{case_id}] ERROR: {exc!r} — skipping; rerun later to retry")
            continue
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                case_id, round(score, 4),
                len(raw_answer or ""), len(san_answer or ""),
                (raw_resp or "").replace("\n", " ").strip()[:200],
            ])
        scored_now += 1
        elapsed = time.monotonic() - started
        print(f"  [{case_id}] u_judge={score:.4f}  "
              f"({scored_now}/{len(todo)}; {elapsed:.1f}s elapsed)", flush=True)

    print(f"\n[ok] {len(done) + scored_now} judge scores in {out_path}")


if __name__ == "__main__":
    main()
