# 250-case merged run

## Files

- `data/merged.json`: all 250 source cases merged from `anil.json`, `new_150.json`, and `perhat.json`
- `data/merged_manual_curated.json`: deterministic curated sanitizer baseline used as the 5th-case replacement
- `results/merged_250_v2/utility_results_{identity,garbage,realistic,manual_curated}.csv`
- `results/merged_250_v2/summary.csv`

## Run mode

This run used:

```bash
python3 scripts/run_utility_pipeline.py \
  --data data/merged.json \
  --llm mock \
  --precomputed-sanitized data/merged_manual_curated.json \
  --sanitizers identity garbage realistic manual_curated \
  --out results/merged_250_v2/utility_results.csv
```

`MockLLM` was used because this environment did not have an OpenAI API key or
an Ollama installation available.

## Headline numbers

At `tau = 0.80`:

- `identity`: `U_final = 1.0000`, `UPR = 100%`
- `garbage`: `U_final = 0.6800`, `UPR = 52%`
- `realistic`: `U_final = 0.9972`, `UPR = 100%`
- `manual_curated`: `U_final = 0.9882`, `UPR = 100%`

## Caveats

- These are **not** directly comparable to the earlier checked-in 50-case
  results that were produced with a different target-LLM setup.
- `MockLLM` is useful for pipeline wiring and regression checks, but it is too
  keyword-driven to serve as the final report benchmark. The biggest symptom is
  that even the `garbage` baseline remains unrealistically high.
- The curated sanitizer initially underperformed because the phrase
  `target market` triggered the mock model's go-to-market response template.
  That wording was changed to `operating region`, after which the curated pass
  behaved as intended.

## Saved-for-later dataset notes

- Structurally, the dataset is clean: 250 unique IDs, no duplicate ideas, and
  no duplicate questions.
- All 250 questions still contain named entities, acronyms, or otherwise
  specific tokens. For final privacy analysis, the sanitizer should cover the
  `QUESTION` field as well as the `IDEA` field.
- The `new_150` slice is denser in named technologies, institutions, and
  geography than the `perhat` slice, so it is a harder stress-test for
  sanitizers. That is fine to keep, but it is worth acknowledging in analysis.
