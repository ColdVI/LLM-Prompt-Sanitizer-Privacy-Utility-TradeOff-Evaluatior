"""Generate target-LLM answers for the 250-case merged sanitized dataset.

Run twice (once per side) per provider:

    # raw answers (input_id, original_idea, original_question)
    python scripts/generate_answers.py --side raw --provider gemini \\
        --out data/answers_raw_gemini.json

    # sanitized answers (output_id, sanitized_idea, original_question)
    python scripts/generate_answers.py --side san --provider gemini \\
        --out data/answers_san_gemini.json

The two output files are kept in separate JSON arrays so that the judge
pass can compare them blindly (it never sees that one was sanitized).

Each call writes to disk immediately after the answer is received, so the
script is interruptible and resumable: re-running with the same --out
file will skip any IDs already present in the file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.llm import build_llm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def load_done_ids(path: Path, id_field: str) -> tuple[list[dict], set[str]]:
    """Read existing output JSON if any; return (records, done_ids)."""
    if not path.exists():
        return [], set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
    except json.JSONDecodeError:
        print(f"  [resume] {path} is malformed, starting fresh")
        return [], set()
    if not isinstance(records, list):
        return [], set()
    done = {r[id_field] for r in records if id_field in r}
    return records, done


def save_atomic(path: Path, records: list[dict]) -> None:
    """Write records to a temp file then rename, so a crash mid-write
    cannot corrupt the JSON the next run resumes from."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/merged_sanitized.json")
    ap.add_argument("--side", choices=["raw", "san"], required=True)
    ap.add_argument("--provider", choices=["gemini", "groq", "ollama", "openai", "mock"],
                    required=True)
    ap.add_argument("--model", default=None,
                    help="Override the provider's default model name.")
    ap.add_argument("--out", required=True,
                    help="Path to the output answers JSON (resumable).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap the number of cases (for dry runs).")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if args.limit is not None:
        cases = cases[: args.limit]

    if args.side == "raw":
        id_field = "input_id"
        idea_field = "original_idea"
    else:
        id_field = "output_id"
        idea_field = "sanitized_idea"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records, done = load_done_ids(out_path, id_field)
    if done:
        print(f"  [resume] {len(done)} already in {out_path}, skipping those")

    llm = build_llm(args.provider, args.model)
    print(f"  [llm] provider={args.provider} model={getattr(llm, 'model', '?')}")

    started = time.monotonic()
    n_done_before = len(done)
    for i, case in enumerate(cases):
        rid = case[id_field]
        if rid in done:
            continue
        prompt = f"IDEA: {case[idea_field]}\nQUESTION: {case['original_question']}"
        try:
            answer = llm.query(prompt)
        except Exception as exc:
            print(f"  [{rid}] ERROR: {exc!r} — skipping; rerun later to retry")
            continue
        records.append({
            id_field: rid,
            "idea": case[idea_field],
            "question": case["original_question"],
            "answer": answer,
        })
        done.add(rid)
        save_atomic(out_path, records)
        elapsed = time.monotonic() - started
        n_new = len(done) - n_done_before
        print(f"  [{rid}] {len(answer):4d} chars  "
              f"({n_new}/{len(cases) - n_done_before} new; "
              f"{elapsed:.1f}s elapsed)", flush=True)

    print(f"\n[ok] {len(records)} answers in {out_path}")


if __name__ == "__main__":
    main()
