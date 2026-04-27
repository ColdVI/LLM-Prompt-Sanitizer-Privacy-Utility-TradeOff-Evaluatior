#!/usr/bin/env python3
"""
sanitize_dataset.py — Batch-sanitize a data/raw/*.json file via the local LLM sanitizer.

The script:
  1. Lets you pick a JSON file from the data/raw/ folder (interactive or --file).
  2. Lets you pick the Ollama model used for sanitization (interactive or --model).
  3. Sends each record's `idea` field to the Flask sanitizer at localhost:5174/sanitize.
  4. Writes a JSON output file that maps every input record's `id` to a new
     output `id` plus the sanitized idea text.

Requirements:
  - Flask sanitizer running:  python src/sanitizer.py        (port 5174)
  - Ollama running:           ollama serve                   (port 11434)
  - Python package:           pip install httpx

Usage examples:
  # Fully interactive — prompts for both file and model
  python scripts/sanitize_dataset.py

  # Pre-select the input file
  python scripts/sanitize_dataset.py --file data/raw/anil.json

  # Pre-select both file and model (fully non-interactive)
  python scripts/sanitize_dataset.py --file data/raw/anil.json --model gemma4:e4b

  # List available data files and exit
  python scripts/sanitize_dataset.py --list-files

  # List available Ollama models and exit
  python scripts/sanitize_dataset.py --list-models

  # Custom output path and sanitizer/Ollama URLs
  python scripts/sanitize_dataset.py --file data/raw/bugra.json --out results/bugra_san.json
  python scripts/sanitize_dataset.py --sanitizer-url http://localhost:5174/sanitize
  python scripts/sanitize_dataset.py --ollama-url http://localhost:11434

Output JSON schema
------------------
{
  "metadata": {
    "input_file":     "data/raw/anil.json",
    "model":          "gemma4:e4b",
    "sanitizer_url":  "http://localhost:5174/sanitize",
    "timestamp":      "2026-04-26T14:03:00"
  },
  "records": [
    {
      "input_id":       "anil-001",
      "output_id":      "anil-001-san",
      "original_idea":  "...",
      "sanitized_idea": "..."
    },
    ...
  ]
}
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional httpx import — give a clear error if missing
# ---------------------------------------------------------------------------
try:
    import httpx
except ImportError:
    sys.exit(
        "[error] 'httpx' is required but not installed.\n"
        "        Run:  pip install httpx"
    )

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------
PROJECT_ROOT    = Path(__file__).resolve().parent.parent
DATA_DIR        = PROJECT_ROOT / "data" / "raw"
SANITIZED_DIR   = PROJECT_ROOT / "data" / "sanitized"
DEFAULT_SAN_URL = "http://localhost:5174/sanitize"
DEFAULT_OLL_URL = "http://localhost:11434"
DEFAULT_MODEL   = "gemma4:e4b"
DEFAULT_TEMP    = 0.2
STREAM_TIMEOUT  = 300.0   # seconds per record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def list_data_files() -> list[Path]:
    """Return all *.json files inside DATA_DIR, sorted by name."""
    if not DATA_DIR.exists():
        sys.exit(f"[error] data directory not found: {DATA_DIR}")
    files = sorted(DATA_DIR.glob("*.json"))
    if not files:
        sys.exit(f"[error] no JSON files found in {DATA_DIR}")
    return files


def pick_from_list(prompt: str, options: list[str]) -> str:
    """Simple numbered interactive picker. Returns the chosen option string."""
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    while True:
        raw = input(f"Enter number (1-{len(options)}): ").strip()
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return options[idx]
        print(f"  Please enter a number between 1 and {len(options)}.")


def fetch_ollama_models(ollama_url: str) -> list[str]:
    """Query Ollama for locally available models. Falls back to empty list on error."""
    try:
        resp = httpx.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception as exc:
        print(f"[warn] could not reach Ollama at {ollama_url}: {exc}")
        return []


def sanitize_idea(
    idea: str,
    question: str,
    *,
    sanitizer_url: str,
    ollama_url: str,
    model: str,
    temperature: float,
) -> str:
    """
    POST to the Flask sanitizer and collect the streaming NDJSON response.
    Passes both the idea and the question so the LLM can tailor sanitization
    to preserve whatever is needed to answer the question.
    Returns the full sanitized idea string.
    """
    payload = {
        "idea":        idea,
        "question":    question,
        "ollama_url":  ollama_url,
        "model":       model,
        "temperature": temperature,
    }
    parts: list[str] = []
    with httpx.stream(
        "POST",
        sanitizer_url,
        json=payload,
        timeout=STREAM_TIMEOUT,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in obj:
                raise RuntimeError(f"Sanitizer returned error: {obj['error']}")
            chunk = obj.get("chunk")
            if chunk:
                parts.append(chunk)
            if obj.get("done"):
                break
    return "".join(parts).strip()


def make_output_id(input_id: str) -> str:
    """Derive an output ID from the input ID by appending '-san'."""
    return f"{input_id}-san"


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run(
    input_file: Path,
    model: str,
    sanitizer_url: str,
    ollama_url: str,
    temperature: float,
    out_path: Path,
) -> None:
    # Load dataset
    with open(input_file, encoding="utf-8") as f:
        dataset: list[dict] = json.load(f)

    print(f"\n{'='*66}")
    print(f"  Input file : {input_file.relative_to(PROJECT_ROOT)}")
    print(f"  Records    : {len(dataset)}")
    print(f"  Model      : {model}")
    print(f"  Sanitizer  : {sanitizer_url}")
    print(f"  Output     : {out_path.relative_to(PROJECT_ROOT)}")
    print(f"{'='*66}\n")

    records: list[dict] = []

    for i, case in enumerate(dataset, 1):
        input_id  = case.get("id", f"record-{i}")
        idea      = case.get("idea", "")
        question  = case.get("question", "")
        output_id = make_output_id(input_id)

        print(f"[{i:>3}/{len(dataset)}] {input_id} ...", end=" ", flush=True)

        try:
            sanitized = sanitize_idea(
                idea,
                question,
                sanitizer_url=sanitizer_url,
                ollama_url=ollama_url,
                model=model,
                temperature=temperature,
            )
            status = "ok"
        except Exception as exc:
            sanitized = ""
            status = f"ERROR: {exc}"
            print(f"\n         [!] {status}")

        if status == "ok":
            print("done")

        records.append({
            "input_id":        input_id,
            "output_id":       output_id,
            "original_idea":   idea,
            "original_question": question,
            "sanitized_idea":  sanitized,
            "status":          status,
        })

        # Write incrementally so progress is never lost on early exit
        _write_output(out_path, input_file, model, sanitizer_url, records)

    n_ok  = sum(1 for r in records if r["status"] == "ok")
    n_err = len(records) - n_ok
    print(f"\nDone. {n_ok} succeeded, {n_err} failed.")
    print(f"Output: {out_path}")


def _write_output(
    out_path: Path,
    input_file: Path,
    model: str,
    sanitizer_url: str,
    records: list[dict],
) -> None:
    """Write (or overwrite) the output JSON file with current progress."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "input_file":    str(input_file.relative_to(PROJECT_ROOT)),
            "model":         model,
            "sanitizer_url": sanitizer_url,
            "timestamp":     datetime.now().isoformat(timespec="seconds"),
            "total_records": len(records),
        },
        "records": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sanitize_dataset.py",
        description="Batch-sanitize a data/*.json file via the local LLM sanitizer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--file", "-f",
        metavar="PATH",
        help="Path to the input JSON file (e.g. data/anil.json). "
             "If omitted, an interactive picker is shown.",
    )
    ap.add_argument(
        "--model", "-m",
        metavar="MODEL",
        default=None,
        help=f"Ollama model for sanitization (e.g. gemma4:e4b, llama3.2:3b). "
             f"If omitted, an interactive picker is shown. "
             f"Default when no models are found: {DEFAULT_MODEL}",
    )
    ap.add_argument(
        "--out", "-o",
        metavar="PATH",
        default=None,
        help="Output JSON file path. "
             "Defaults to data/sanitized/sanitized_<stem>_<model>_<timestamp>.json",
    )
    ap.add_argument(
        "--sanitizer-url",
        metavar="URL",
        default=DEFAULT_SAN_URL,
        help=f"Flask sanitizer endpoint. Default: {DEFAULT_SAN_URL}",
    )
    ap.add_argument(
        "--ollama-url",
        metavar="URL",
        default=DEFAULT_OLL_URL,
        help=f"Ollama base URL. Default: {DEFAULT_OLL_URL}",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMP,
        help=f"Sampling temperature. Default: {DEFAULT_TEMP}",
    )
    ap.add_argument(
        "--list-files",
        action="store_true",
        help="Print all JSON files in data/ and exit.",
    )
    ap.add_argument(
        "--list-models",
        action="store_true",
        help="Print all locally available Ollama models and exit.",
    )
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    # ---- info-only flags ----
    if args.list_files:
        print("Available input files:")
        for p in list_data_files():
            print(f"  {p.relative_to(PROJECT_ROOT)}")
        return

    if args.list_models:
        models = fetch_ollama_models(args.ollama_url)
        if models:
            print("Available Ollama models:")
            for m in models:
                print(f"  {m}")
        else:
            print("[warn] No models found (is Ollama running?)")
        return

    # ---- resolve input file ----
    if args.file:
        input_file = Path(args.file)
        if not input_file.is_absolute():
            input_file = PROJECT_ROOT / input_file
        if not input_file.exists():
            sys.exit(f"[error] file not found: {input_file}")
    else:
        data_files = list_data_files()
        chosen = pick_from_list(
            "Select an input file:",
            [str(p.relative_to(PROJECT_ROOT)) for p in data_files],
        )
        input_file = PROJECT_ROOT / chosen

    # ---- resolve model ----
    if args.model:
        model = args.model
    else:
        available = fetch_ollama_models(args.ollama_url)
        if available:
            model = pick_from_list("Select a sanitization model:", available)
        else:
            print(f"[warn] Could not list models — using default: {DEFAULT_MODEL}")
            model = DEFAULT_MODEL

    # ---- resolve output path ----
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_model = model.replace(":", "_").replace("/", "_")
        out_name  = f"sanitized_{input_file.stem}_{safe_model}_{ts}.json"
        out_path  = SANITIZED_DIR / out_name

    # ---- run ----
    run(
        input_file=input_file,
        model=model,
        sanitizer_url=args.sanitizer_url,
        ollama_url=args.ollama_url,
        temperature=args.temperature,
        out_path=out_path,
    )


if __name__ == "__main__":
    main()
