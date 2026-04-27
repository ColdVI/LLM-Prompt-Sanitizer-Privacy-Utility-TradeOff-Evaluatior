#!/usr/bin/env python3
"""
Run privacy evaluation for all sanitized datasets and export one CSV.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from privacy_evaluation import PrivacyEvaluationPipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SANITIZED_DIR = PROJECT_ROOT / "data" / "sanitized"
OUTPUT_COLUMNS = [
    "input_id",
    "output_id",
    "semantic_distance",
    "d_anchor",
    "anchor_overshoot",
    "keyphrase_perplexity",
    "d_norm",
    "ppl_norm",
    "privacy_score_geometric",
    "privacy_score_harmonic",
    "privacy_score",
]


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_source_index(source_path: Path) -> dict[str, dict]:
    rows = _load_json(source_path)
    index: dict[str, dict] = {}
    for row in rows:
        index[row["id"]] = row
    return index


def _resolve_source_path(sanitized_payload: dict) -> Path:
    rel = sanitized_payload.get("metadata", {}).get("input_file")
    if not rel:
        raise ValueError("missing metadata.input_file in sanitized payload")
    return PROJECT_ROOT / rel


def _build_eval_rows(sanitized_file: Path) -> list[dict]:
    payload = _load_json(sanitized_file)
    source_path = _resolve_source_path(payload)
    source_index = _build_source_index(source_path)

    out: list[dict] = []
    for rec in payload.get("records", []):
        if rec.get("status") != "ok":
            continue
        source = source_index.get(rec["input_id"])
        if source is None:
            continue
        out.append(
            {
                "dataset_file": sanitized_file.name,
                "input_file": str(payload["metadata"]["input_file"]),
                "input_id": rec["input_id"],
                "output_id": rec["output_id"],
                "raw_prompt": rec["original_idea"],
                "sanitized_prompt": rec["sanitized_idea"],
                "domain": source.get("domain", ""),
                "sub_domain": source.get("sub_domain", ""),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate privacy for all data/sanitized/sanitized_*.json files."
    )
    parser.add_argument(
        "--glob",
        default="sanitized_*.json",
        help="Glob under data/sanitized/ for sanitized files (default: sanitized_*.json).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path. Default: data/results_privacy_all_sanitized_<timestamp>.csv",
    )
    args = parser.parse_args()

    sanitized_files = sorted(SANITIZED_DIR.glob(args.glob))
    if not sanitized_files:
        raise SystemExit(f"No files matched: {SANITIZED_DIR / args.glob}")

    all_rows: list[dict] = []
    for sfile in sanitized_files:
        all_rows.extend(_build_eval_rows(sfile))

    if not all_rows:
        raise SystemExit("No valid records found to evaluate.")

    pipeline = PrivacyEvaluationPipeline()
    eval_input = [
        {
            "raw_prompt": row["raw_prompt"],
            "sanitized_prompt": row["sanitized_prompt"],
            "domain": row["domain"],
            "sub_domain": row["sub_domain"],
        }
        for row in all_rows
    ]
    metrics_df = pipeline.evaluate(eval_input)
    meta_df = pd.DataFrame(
        [
            {
                "input_id": row["input_id"],
                "output_id": row["output_id"],
            }
            for row in all_rows
        ]
    )

    final_df = pd.concat([meta_df, metrics_df], axis=1)
    final_df = final_df.drop(
        columns=["raw_prompt", "sanitized_prompt", "domain", "sub_domain", "keyphrases"],
        errors="ignore",
    )
    final_df["anchor_overshoot"] = final_df["anchor_overshoot"].astype(int)
    final_df = final_df[OUTPUT_COLUMNS]
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = PROJECT_ROOT / "results" / f"results_privacy_all_sanitized_{ts}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved {len(final_df)} rows to: {out_path}")


if __name__ == "__main__":
    main()
