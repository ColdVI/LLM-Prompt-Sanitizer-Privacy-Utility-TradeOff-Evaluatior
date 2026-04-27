"""Combine raw answers, sanitized answers, and judge scores into the
final per-case utility CSV used by the report.

For each case this computes:
- u_embed (Sentence-BERT cosine on R_raw vs R_san)  [local, no API]
- u_bert  (BERTScore F1 on R_raw vs R_san)          [local, no API]
- u_rouge (ROUGE-L F1, audit only — NOT in composite)
- u_judge (loaded from a judge CSV)
- u_final = w_embed*u_embed + w_bert*u_bert + w_judge*u_judge

Output schema (one row per case):
    case_id, u_embed, u_bert, u_rouge, u_judge, u_final, preserved,
    raw_answer_chars, san_answer_chars

This script accepts both the older judge CSV schema:
    case_id,u_judge

and the current schema:
    input_id,utility_score

Usage:
    python3 scripts/build_utility_csv.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utility.utility import UtilityScorer


DEFAULT_RAW = Path("data/answers/answers_raw_gemma3_12b_structured.json")
DEFAULT_SAN = Path("data/answers/answers_san_gemma3_12b_structured.json")
DEFAULT_JUDGE = Path("data/judge prompts/answers_struct.csv")
DEFAULT_OUT = Path("results/utility_results_gemma3_12b_structured.csv")
DEFAULT_SUMMARY_OUT = Path("results/utility_summary_gemma3_12b_structured.csv")


def _pick_column(fieldnames: list[str], candidates: tuple[str, ...], kind: str) -> str:
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise SystemExit(
        f"Judge CSV is missing a {kind} column. "
        f"Expected one of: {', '.join(candidates)}"
    )


def _normalize_score(value: str) -> float:
    score = float(value)
    if score > 1.0 and score <= 100.0:
        score /= 100.0
    return max(0.0, min(1.0, score))


def load_judge(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"Judge CSV has no header: {path}")
        id_col = _pick_column(list(reader.fieldnames), ("case_id", "input_id"), "case-id")
        score_col = _pick_column(
            list(reader.fieldnames),
            ("u_judge", "utility_score", "judge_score", "score"),
            "score",
        )
        for row in reader:
            cid = (row.get(id_col) or "").strip()
            if not cid:
                continue
            try:
                out[cid] = _normalize_score((row.get(score_col) or "").strip())
            except (TypeError, ValueError, KeyError):
                continue
    return out


def load_answers(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit(f"Expected a JSON array in {path}")
    return data


def raw_case_id(record: dict) -> str | None:
    value = record.get("input_id") or record.get("case_id")
    return value.strip() if isinstance(value, str) and value.strip() else None


def san_case_id(record: dict) -> str | None:
    value = record.get("output_id") or record.get("input_id") or record.get("case_id")
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    return value[: -len("-san")] if value.endswith("-san") else value


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def write_summary(
    path: Path,
    *,
    n: int,
    tau: float,
    u_embeds: list[float],
    u_berts: list[float],
    u_rouges: list[float],
    u_judges: list[float],
    finals: list[float],
    n_preserved: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "N", "mean_u_embed", "mean_u_bert", "mean_u_rouge",
            "mean_u_judge", "mean_u_final", "UPR", "tau",
        ])
        writer.writerow([
            n,
            round(mean(u_embeds), 4),
            round(mean(u_berts), 4),
            round(mean(u_rouges), 4),
            round(mean(u_judges), 4),
            round(mean(finals), 4),
            round(n_preserved / n, 4) if n else 0.0,
            tau,
        ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DEFAULT_RAW))
    ap.add_argument("--san", default=str(DEFAULT_SAN))
    ap.add_argument("--judge", default=str(DEFAULT_JUDGE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--summary-out", default=str(DEFAULT_SUMMARY_OUT))
    ap.add_argument("--tau", type=float, default=0.70)
    ap.add_argument(
        "--no-real-metrics",
        action="store_true",
        help="Use lightweight pure-python metric fallbacks for smoke tests.",
    )
    args = ap.parse_args()

    raw_records = load_answers(Path(args.raw))
    san_records = load_answers(Path(args.san))
    judge_by_id = load_judge(Path(args.judge))

    raw_by_id = {}
    for record in raw_records:
        case_id = raw_case_id(record)
        if case_id:
            raw_by_id[case_id] = record

    san_by_id = {}
    for record in san_records:
        case_id = san_case_id(record)
        if case_id:
            san_by_id[case_id] = record

    pairs: list[tuple[str, str, str, float]] = []
    missing_judge: list[str] = []
    missing_sanitized: list[str] = []
    for raw in raw_records:
        case_id = raw_case_id(raw)
        if case_id is None:
            continue
        san = san_by_id.get(case_id)
        if san is None:
            missing_sanitized.append(case_id)
            continue
        raw = raw_by_id.get(case_id)
        if raw is None:
            continue
        if case_id not in judge_by_id:
            missing_judge.append(case_id)
            continue
        pairs.append((case_id, raw.get("answer", ""), san.get("answer", ""),
                      judge_by_id[case_id]))

    if missing_sanitized:
        print(f"  [warn] {len(missing_sanitized)} cases missing sanitized answers "
              f"(first 5: {missing_sanitized[:5]}) — they will be excluded")
    if missing_judge:
        print(f"  [warn] {len(missing_judge)} pairs missing judge scores "
              f"(first 5: {missing_judge[:5]}) — they will be excluded")
    if not pairs:
        raise SystemExit("No fully-scored pairs found.")

    scorer = UtilityScorer(tau=args.tau, use_real_metrics=not args.no_real_metrics)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Batch u_embed for speed; u_bert and u_rouge stay per-pair.
    raws = [p[1] for p in pairs]
    sans = [p[2] for p in pairs]
    print(f"  [embed] computing u_embed in batch over {len(pairs)} pairs ...")
    u_embeds = scorer.u_embed_batch(raws, sans)

    n_preserved = 0
    u_berts: list[float] = []
    u_rouges: list[float] = []
    u_judges: list[float] = []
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
            u_berts.append(u_bert)
            u_rouges.append(u_rouge)
            u_judges.append(u_judge)
            finals.append(u_final)
            writer.writerow([
                case_id, round(u_emb, 4), round(u_bert, 4), round(u_rouge, 4),
                round(u_judge, 4), round(u_final, 4), preserved,
                len(r_raw or ""), len(r_san or ""),
            ])
            print(f"  [{case_id}] U_final={u_final:.4f} preserved={preserved}",
                  flush=True)

    n = len(pairs)
    summary_out = Path(args.summary_out) if args.summary_out else None
    if summary_out is not None:
        write_summary(
            summary_out,
            n=n,
            tau=args.tau,
            u_embeds=u_embeds,
            u_berts=u_berts,
            u_rouges=u_rouges,
            u_judges=u_judges,
            finals=finals,
            n_preserved=n_preserved,
        )
    print(f"\n[ok] {n} rows -> {out_path}")
    print(f"     U_embed mean={mean(u_embeds):.4f}")
    print(f"     U_bert  mean={mean(u_berts):.4f}")
    print(f"     U_rouge mean={mean(u_rouges):.4f}")
    print(f"     U_judge mean={mean(u_judges):.4f}")
    print(f"     U_final mean={mean(finals):.4f}  UPR={n_preserved/n*100:.1f}% (tau={args.tau})")
    if summary_out is not None:
        print(f"     summary -> {summary_out}")


if __name__ == "__main__":
    main()
