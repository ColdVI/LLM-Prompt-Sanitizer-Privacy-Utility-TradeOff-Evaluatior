"""Print one batch of cases from data/sanitized/merged_sanitized.json (or judge pairs
from already-generated answers) as a JSON blob you can paste into ChatGPT
or Claude alongside one of the three prompt templates in MANUAL_PROMPTS.md.

Usage:
    # Raw side (input_id + original_idea + original_question)
    python scripts/print_batch.py --side raw  --batch 0 --size 25

    # Sanitized side (output_id + sanitized_idea + original_question)
    python scripts/print_batch.py --side san  --batch 0 --size 25

    # Judge pairs (needs both answers files to exist already)
    python scripts/print_batch.py --side judge --batch 0 --size 25 \\
        --raw data/answers/answers_raw_gpt.json --san data/answers/answers_san_gpt.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sanitized/merged_sanitized.json")
    ap.add_argument("--side", choices=["raw", "san", "judge"], required=True)
    ap.add_argument("--batch", type=int, required=True, help="0-indexed batch number")
    ap.add_argument("--size", type=int, default=25)
    ap.add_argument("--raw", default=None,
                    help="(judge only) path to answers_raw_<provider>.json")
    ap.add_argument("--san", default=None,
                    help="(judge only) path to answers_san_<provider>.json")
    args = ap.parse_args()

    if args.side in ("raw", "san"):
        with open(args.data, "r", encoding="utf-8") as f:
            cases = json.load(f)
        start = args.batch * args.size
        end = start + args.size
        slice_ = cases[start:end]
        if not slice_:
            print(f"# (empty — batch {args.batch} of size {args.size} is past end "
                  f"of {len(cases)} records)", file=sys.stderr)
            return
        if args.side == "raw":
            out = [
                {"input_id": c["input_id"],
                 "original_idea": c["original_idea"],
                 "original_question": c["original_question"]}
                for c in slice_
            ]
        else:
            out = [
                {"output_id": c["output_id"],
                 "sanitized_idea": c["sanitized_idea"],
                 "original_question": c["original_question"]}
                for c in slice_
            ]
        print(f"# Batch {args.batch} of side={args.side}, "
              f"records {start}..{start+len(out)-1} (of {len(cases)})",
              file=sys.stderr)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    # judge mode
    if not (args.raw and args.san):
        raise SystemExit("--raw and --san are required for --side judge")
    with open(args.raw, "r", encoding="utf-8") as f:
        raws = json.load(f)
    with open(args.san, "r", encoding="utf-8") as f:
        sans = json.load(f)
    raw_by_id = {r["input_id"]: r["answer"] for r in raws if "input_id" in r}
    san_by_id = {r["output_id"]: r["answer"] for r in sans if "output_id" in r}
    pairs: list[dict] = []
    for output_id, ans_b in san_by_id.items():
        if not output_id.endswith("-san"):
            continue
        case_id = output_id[: -len("-san")]
        if case_id not in raw_by_id:
            continue
        pairs.append({
            "case_id": case_id,
            "answer_a": raw_by_id[case_id],
            "answer_b": ans_b,
        })
    pairs.sort(key=lambda p: p["case_id"])
    start = args.batch * args.size
    end = start + args.size
    slice_ = pairs[start:end]
    if not slice_:
        print(f"# (empty — batch {args.batch} of size {args.size} is past end "
              f"of {len(pairs)} pairs)", file=sys.stderr)
        return
    print(f"# Judge batch {args.batch}, pairs {start}..{start+len(slice_)-1} "
          f"(of {len(pairs)})", file=sys.stderr)
    print(json.dumps(slice_, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
