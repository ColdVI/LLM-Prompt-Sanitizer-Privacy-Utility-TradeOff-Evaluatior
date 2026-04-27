"""Merge the 5 per-teammate sanitized JSON files into one 250-case dataset.

Each input file is shaped as:
    {"metadata": {...}, "records": [
        {"input_id": "...", "output_id": "...-san",
         "original_idea": "...", "original_question": "...",
         "sanitized_idea": "..."}, ...]}

Output: a flat array of 250 records with the same per-record schema, written
to data/sanitized/merged_sanitized.json. This is the dataset that downstream answer-
generation and judge scripts consume.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


REQUIRED_FIELDS = (
    "input_id", "output_id", "original_idea",
    "original_question", "sanitized_idea",
)


def load_records(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "records" not in data:
        raise SystemExit(f"{path}: expected dict with 'records' key")
    records = data["records"]
    for i, rec in enumerate(records):
        missing = [k for k in REQUIRED_FIELDS if k not in rec]
        if missing:
            raise SystemExit(f"{path}[{i}]: missing fields {missing}")
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/sanitized/sanitized_*_gemma4_e4b_*.json",
                    help="Glob for input sanitized JSON files.")
    ap.add_argument("--out", default="data/sanitized/merged_sanitized.json")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.glob))
    if not paths:
        raise SystemExit(f"No files matched {args.glob!r}")

    all_records: list[dict] = []
    seen_ids: set[str] = set()
    for p in paths:
        recs = load_records(p)
        for r in recs:
            if r["input_id"] in seen_ids:
                raise SystemExit(f"Duplicate input_id {r['input_id']} in {p}")
            seen_ids.add(r["input_id"])
        all_records.extend(recs)
        print(f"  + {len(recs):3d} from {Path(p).name}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)
    print(f"\n[ok] {len(all_records)} records -> {args.out}")


if __name__ == "__main__":
    main()
