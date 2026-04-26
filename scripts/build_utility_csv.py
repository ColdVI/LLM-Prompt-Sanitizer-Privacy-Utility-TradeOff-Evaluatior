"""Combine raw answers, sanitized answers, and judge scores into the
final per-case utility CSV used by the report.

For each (input_id, output_id) pair this computes:
- u_embed (Sentence-BERT cosine on R_raw vs R_san)  [local, no API]
- u_bert  (BERTScore F1 on R_raw vs R_san)          [local, no API]
- u_rouge (ROUGE-L F1, audit only — NOT in composite)
- u_judge (loaded from the judge CSV; LLM-as-judge similarity)
- u_final = 0.5*u_embed + 0.3*u_bert + 0.2*u_judge

Output schema (one row per case):
    case_id, u_embed, u_bert, u_rouge, u_judge, u_final, preserved,
    raw_answer_chars, san_answer_chars

Usage:
    python scripts/build_utility_csv.py \\
        --raw   data/answers_raw_gemini.json \\
        --san   data/answers_san_gemini.json \\
        --judge results/judge_scores_gemini.csv \\
        --out   results/utility_results_gemini.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.services.evaluation.utility import UtilityScorer


def load_judge(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("case_id")
            try:
                out[cid] = float(row["u_judge"])
            except (TypeError, ValueError, KeyError):
                continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--san", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=0.80)
    args = ap.parse_args()

    with open(args.raw, "r", encoding="utf-8") as f:
        raw_records = json.load(f)
    with open(args.san, "r", encoding="utf-8") as f:
        san_records = json.load(f)
    judge_by_id = load_judge(Path(args.judge))

    raw_by_id = {r["input_id"]: r for r in raw_records if "input_id" in r}
    san_by_id = {r["output_id"]: r for r in san_records if "output_id" in r}

    pairs: list[tuple[str, str, str, float]] = []
    missing_judge: list[str] = []
    for output_id, san in san_by_id.items():
        if not output_id.endswith("-san"):
            continue
        case_id = output_id[: -len("-san")]
        raw = raw_by_id.get(case_id)
        if raw is None:
            continue
        if case_id not in judge_by_id:
            missing_judge.append(case_id)
            continue
        pairs.append((case_id, raw.get("answer", ""), san.get("answer", ""),
                      judge_by_id[case_id]))

    if missing_judge:
        print(f"  [warn] {len(missing_judge)} pairs missing judge scores "
              f"(first 5: {missing_judge[:5]}) — they will be excluded")
    if not pairs:
        raise SystemExit("No fully-scored pairs found.")

    scorer = UtilityScorer(tau=args.tau)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Batch u_embed for speed; u_bert and u_rouge stay per-pair.
    raws = [p[1] for p in pairs]
    sans = [p[2] for p in pairs]
    print(f"  [embed] computing u_embed in batch over {len(pairs)} pairs ...")
    u_embeds = scorer.u_embed_batch(raws, sans)

    n_preserved = 0
    finals: list[float] = []
    print(f"  [score] computing u_bert + u_rouge per pair ...")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id", "u_embed", "u_bert", "u_rouge", "u_judge",
            "u_final", "preserved", "raw_answer_chars", "san_answer_chars",
        ])
        for (case_id, r_raw, r_san, u_judge), u_emb in zip(pairs, u_embeds):
            u_bert = scorer.u_bert(r_raw, r_san)
            u_rouge = scorer.u_rouge(r_raw, r_san)
            u_final = scorer.combine_scores(u_emb, u_bert, u_judge)
            preserved = u_final >= args.tau
            n_preserved += int(preserved)
            finals.append(u_final)
            writer.writerow([
                case_id, round(u_emb, 4), round(u_bert, 4), round(u_rouge, 4),
                round(u_judge, 4), round(u_final, 4), preserved,
                len(r_raw or ""), len(r_san or ""),
            ])
            print(f"  [{case_id}] U_final={u_final:.4f} preserved={preserved}",
                  flush=True)

    n = len(pairs)
    mean_final = sum(finals) / n
    print(f"\n[ok] {n} rows -> {out_path}")
    print(f"     U_final mean={mean_final:.4f}  UPR={n_preserved/n*100:.1f}% (tau={args.tau})")


if __name__ == "__main__":
    main()
