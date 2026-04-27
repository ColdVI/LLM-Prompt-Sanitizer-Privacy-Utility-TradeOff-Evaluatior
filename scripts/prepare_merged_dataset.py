"""Build data/raw/merged.json from the repo's source datasets.

By default this script merges every JSON file under data/raw/ except
generated files whose basename starts with ``merged``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_KEYS = ("id", "idea", "question")


def source_files(data_dir: Path, out_path: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(data_dir.glob("*.json")):
        if path.resolve() == out_path.resolve():
            continue
        if path.stem.startswith("merged"):
            continue
        files.append(path)
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="data/raw/merged.json")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_path = Path(args.out)
    inputs = source_files(data_dir, out_path)
    if not inputs:
        raise SystemExit(f"No source JSON files found under {data_dir}")

    merged = []
    seen_ids: set[str] = set()
    for path in inputs:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError(f"{path} must contain a JSON array")

        for idx, row in enumerate(rows, start=1):
            missing = [key for key in REQUIRED_KEYS if key not in row]
            if missing:
                raise ValueError(f"{path}:{idx} missing keys: {missing}")
            case_id = row["id"]
            if case_id in seen_ids:
                raise ValueError(f"Duplicate case id across datasets: {case_id}")
            seen_ids.add(case_id)
            merged.append({
                "id": row["id"],
                "idea": row["idea"],
                "question": row["question"],
                "domain": row.get("domain", "generic"),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"[ok] wrote {len(merged)} rows to {out_path}")
    print(f"[sources] {', '.join(path.name for path in inputs)}")


if __name__ == "__main__":
    main()
