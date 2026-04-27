# CS475 Prompt Sanitization Evaluation

This repository evaluates a local prompt sanitizer for preserving utility while
reducing idea leakage before prompts are sent to an external LLM.

## Presentation

- [CS475 presentation/report](report/cs475.pdf)

The current pipeline has four main stages:

1. Sanitize raw idea/question datasets.
2. Generate target-LLM answers for raw and sanitized prompts.
3. Compute utility scores from answer pairs and judge scores.
4. Compute privacy scores and generate report plots.

## Repository Layout

- `data/raw/` - original per-person datasets.
- `data/sanitized/` - sanitized outputs and `merged_sanitized.json`.
- `data/answers/` - target-LLM answers for raw and sanitized prompts.
- `data/judge prompts/` - manual/LLM judge batches and score CSVs.
- `results/` - utility and privacy CSV outputs.
- `plots/` - generated analysis figures.
- `scripts/` - pipeline scripts.
- `llm/` - target LLM client interface and Gemini implementation.
- `utility/` - utility metric implementation.
- `sanitizer/` - local sanitizer service and sanitizer-specific docs.

## Setup

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your Gemini API key:

```powershell
GEMINI_API_KEY=your-gemini-key-here
```

The target LLM client currently supports Gemini through `llm.build_llm`.

## Common Workflows

### Merge Sanitized Datasets

```powershell
python scripts/build_merged_sanitized.py
```

This reads `data/sanitized/sanitized_*_gemma4_e4b_*.json` and writes
`data/sanitized/merged_sanitized.json`.

### Generate Target Answers

Raw answers:

```powershell
python scripts/generate_answers.py `
  --side raw `
  --provider gemini `
  --out data/answers/answers_raw_gemini.json
```

Sanitized answers:

```powershell
python scripts/generate_answers.py `
  --side san `
  --provider gemini `
  --out data/answers/answers_san_gemini.json
```

Both answer-generation scripts are resumable. Re-running with the same output
file skips already completed IDs.

### Build Utility CSVs

To rebuild utility results from existing answer files and judge scores:

```powershell
python scripts/run_utility_pipeline.py `
  --skip-answer-generation `
  --raw-answers data/answers/answers_raw_gemma3_12b_structured.json `
  --san-answers data/answers/answers_san_gemma3_12b_structured.json `
  --prefix gemma3_12b_structured
```

This writes:

- `results/utility_results_gemma3_12b_structured.csv`
- `results/utility_summary_gemma3_12b_structured.csv`

For a fast smoke test without loading BERT/SentenceTransformer metric models,
add `--no-real-metrics`. Do not use that flag for final reported results.

### Privacy Evaluation

Run privacy evaluation over all sanitized datasets:

```powershell
python scripts/run_privacy_evaluation_all_sanitized.py
```

This reads `data/sanitized/sanitized_*.json` and writes a timestamped CSV under
`results/`.

### Plot Generation

Generate report-style figures:

```powershell
python scripts/make_figures_250.py
```

Generate the plain-vs-structured comparison plots:

```powershell
python scripts/generate_plain_structured_plots.py
```

## Validation

The scripts were checked with:

```powershell
python -m compileall -q scripts
```

And each script supports `--help` successfully.

Some workflows are intentionally not run during quick validation because they
call external APIs or load large model checkpoints.

