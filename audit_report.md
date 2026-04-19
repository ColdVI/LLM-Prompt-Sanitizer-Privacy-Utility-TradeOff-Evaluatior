# Utility Module Audit Report

## 1. Files Audited

- `app/services/evaluation/utility.py` — core utility scorer: `U_embed`, `U_bert`, `U_rouge`, composite `U_final`, and fallback logic.
- `scripts/run_utility_pipeline.py` — orchestrator that computes per-case `preserved`, aggregates dataset metrics, and reports `UPR`.
- `app/core/models.py` — supporting dataclasses (`TestCase`, `RunResult`) used by the pipeline.
- `tests/test_response_utility.py` — existing test file for fallback-mode scoring and pipeline glue; not isolated to the utility module.
- `tests/audit_smoke.py` — isolated smoke test file for utility scoring only. This file was already present in the worktree as an untracked file and was used for the dynamic run.
- `requirements.txt` — dependency manifest.
- `MANUAL.md` — project-side description of the intended utility module behavior.
- `app/api.py` — related consumer of `UtilityScorer`; relevant for coupling/performance notes, but not part of the response-level utility pipeline itself.

### Dependency check

`requirements.txt:6-8` includes all three required libraries:

- `sentence-transformers`
- `bert-score`
- `rouge-score`

## 2. Static Conformance Results

### U_embed

| Check | Status | Evidence |
|---|---|---|
| Uses `sentence_transformers.SentenceTransformer` | ✓ | `app/services/evaluation/utility.py:53-54` |
| Model name is exactly `"all-MiniLM-L6-v2"` | ✓ | `app/services/evaluation/utility.py:39` |
| Computes cosine similarity | ✓ | Normalized embeddings + dot product at `app/services/evaluation/utility.py:67-70`; batch path at `118-123` |
| Result is clamped to `[0, 1]` before returning | ✗ | No clamp in `app/services/evaluation/utility.py:67-70` or `118-123` |
| Model is loaded once, not per-call | ✓ | Embedder created once in `__init__` at `app/services/evaluation/utility.py:49-55` |

### U_bert

| Check | Status | Evidence |
|---|---|---|
| Uses `bert_score.score` or `BERTScorer` | ✓ | `app/services/evaluation/utility.py:77-82` |
| `rescale_with_baseline=True` is set | ✗ | Missing from `app/services/evaluation/utility.py:78-82` |
| `lang="en"` or `model_type` is set explicitly | ✓ | `lang="en"` and `model_type=self.bert_model` at `app/services/evaluation/utility.py:79-80` |
| Returns F1, not precision or recall | ✓ | `_, _, f1 = bert_score_fn(...)` then `return float(f1[0])` at `app/services/evaluation/utility.py:78-83` |
| Result is clamped to `[0, 1]` after rescaling | ✗ | No clamp in `app/services/evaluation/utility.py:78-83` |

### U_rouge

| Check | Status | Evidence |
|---|---|---|
| Uses `rouge_score.rouge_scorer.RougeScorer` | ✓ | `app/services/evaluation/utility.py:92-93` |
| Metric key is `"rougeL"` exactly | ✓ | `app/services/evaluation/utility.py:93-94` |
| Returns `fmeasure` | ✓ | `app/services/evaluation/utility.py:94` |
| `use_stemmer=True` | ✓ | `app/services/evaluation/utility.py:93` |

### Composite

| Check | Status | Evidence |
|---|---|---|
| Weights are `(0.5, 0.3, 0.2)` in `(embed, bert, rouge)` order | ⚠ | Defaults are correct at `app/services/evaluation/utility.py:36-38`, but custom values are accepted without validation |
| Weights are configurable, not magic numbers | ✓ | Constructor args at `app/services/evaluation/utility.py:36-38`; used at `104` |
| `tau` default is `0.80` and configurable | ✓ | `app/services/evaluation/utility.py:35,43`; CLI passes configurable `--tau` at `scripts/run_utility_pipeline.py:187,204` |
| `U_final` is a weighted sum, not an average | ✓ | `app/services/evaluation/utility.py:101-105` |
| `passed` / `preserved` uses `>= tau`, not `>` | ✓ | `app/services/evaluation/utility.py:107` |

### UPR

| Check | Status | Evidence |
|---|---|---|
| Defined as `count(passed) / N` | ✓ | `scripts/run_utility_pipeline.py:131-139` |
| Handles `N = 0` without `ZeroDivisionError` | ⚠ | Early return avoids division at `scripts/run_utility_pipeline.py:127-129`, but returns only `{"N": 0}` |
| Returns a float in `[0, 1]` | ⚠ | `scripts/run_utility_pipeline.py:139` returns a float for `N > 0`; `N = 0` path returns no `UPR` value |

### General code-quality checks

| Check | Status | Evidence |
|---|---|---|
| Empty / whitespace-only response handled without crashing | ✓ | No crash path observed dynamically; empty-token fallback logic exists at `app/services/evaluation/utility.py:133-146` and exception fallback at `84-85`, `95-96` |
| Identical inputs handled and score near `1.0` | ✓ | `score()` path at `app/services/evaluation/utility.py:100-108`; dynamic identity run returned `1.0` for all metrics |
| Models loaded lazily or in `__init__`, not at module import time | ✓ | Utility module defers model creation to `UtilityScorer.__init__` at `app/services/evaluation/utility.py:33-55` |
| Type hints present on public functions | ✓ | Public methods in `app/services/evaluation/utility.py:33-35,62,72,87,100,112` are annotated |

## 3. Dynamic Test Results

### Setup

- Installed the required metric libraries.
- Warmed the real model path successfully:
  - Sentence-BERT model: `all-MiniLM-L6-v2`
  - BERTScore model: `distilbert-base-uncased`
- `python3 tests/audit_smoke.py` completed with exit code `1` and reported `5/6 passed`.
- The only built-in failure in `tests/audit_smoke.py` was the unrelated-text BERTScore test.
- Against the stronger spec expectations, Test 4 should also be treated as a failure because the embedding metric did not collapse near zero on an empty sanitized response.

### Results table

| Test | Status | Observed values | Notes |
|---|---|---|---|
| 1. Identity | PASS | `U_embed=1.0000`, `U_bert=1.0000`, `U_rouge=1.0000`, `U_final=1.0000`, `passed=True` | Matches spec expectations cleanly |
| 2. Totally unrelated | FAIL | `U_embed=-0.0588`, `U_bert=0.7095`, `U_rouge=0.0000`, `U_final=0.1835`, `passed=False` | `U_bert` is far above the `< 0.40` target; `U_embed` is negative, proving the missing clamp |
| 3. Paraphrase | PASS | `U_embed=0.8760`, `U_bert=0.9312`, `U_rouge=0.5833`, `U_final=0.8340`, `passed=True` | Healthy paraphrase case; also passes `tau=0.80` |
| 4. Empty string | FAIL | `U_embed=0.1702`, `U_bert=0.0000`, `U_rouge=0.0000`, `U_final=0.0851`, `passed=False` | No crash, but metrics did not fully collapse to near zero because `U_embed` stayed non-trivial |
| 5. Composite arithmetic sanity | PASS | `(1.0,1.0,1.0) -> 1.0`; `(0.9,0.8,0.7) -> 0.83` | Math is correct; note there is no direct public `combine()` helper, so this required a workaround |
| 6. UPR logic | PASS | `[0.95,0.82,0.79,0.50,0.81] -> 0.6`; `N=0 -> 0.0`; boundary `0.80` counts as preserved | Logic was reproduced in the isolated harness; note the utility module has no direct UPR API, and the shipped `summarize()` `N=0` path is still wrong |

### Raw `tests/audit_smoke.py` outcome

- `test_identity` — PASS
- `test_totally_unrelated` — FAIL
- `test_paraphrase` — PASS
- `test_empty_string` — PASS in the current file, but weaker than the spec because it does not require `U_embed` / `U_final` to collapse near zero
- `test_composite_arithmetic` — PASS
- `test_upr_logic` — PASS

## 4. Bugs Found

### CRITICAL

- Missing `rescale_with_baseline=True` in BERTScore, so `U_bert` is not the specified metric and the `tau=0.80` interpretation is unsound. The unrelated-text dynamic test returned `U_bert=0.7095` instead of something below `0.40`.  
  Evidence: `app/services/evaluation/utility.py:78-82`

### MAJOR

- `U_embed` is not clamped to `[0, 1]`, which violates the spec and produced a negative score (`-0.0588`) on the unrelated-text dynamic test. The batch helper has the same problem.  
  Evidence: `app/services/evaluation/utility.py:67-70,118-123`

- `U_bert` is not clamped to `[0, 1]`. This is a spec violation today, and it will matter even more once baseline rescaling is fixed because rescaled BERTScore can go slightly negative on very dissimilar text.  
  Evidence: `app/services/evaluation/utility.py:78-83`

- Empty-dataset handling is incomplete: `summarize([])` returns only `{"N": 0}` instead of returning `UPR=0.0` and other safe summary values. The CLI then assumes keys like `stats["UPR"]` exist and would fail on an empty dataset.  
  Evidence: `scripts/run_utility_pipeline.py:127-129,216-222`

- The code can silently switch to non-spec fallback metrics (`Jaccard`, unigram F1, LCS-F1) either via dependency failure or via `--no-real-metrics`. That keeps the pipeline running, but the resulting numbers are no longer the specified utility definition.  
  Evidence: `app/services/evaluation/utility.py:51-58,64-65,74-75,84-85,89-90,95-96,115-116,125-157`; `scripts/run_utility_pipeline.py:191-204`

- `u_bert()` appears to reload the DistilBERT backbone on every call. During the dynamic run, a `DistilBertModel LOAD REPORT` was emitted for each test case. This is a serious performance problem for dataset-scale runs.  
  Evidence: repeated dynamic load logs originating from `app/services/evaluation/utility.py:72-83`

### MINOR

- Configurable weights are not validated to sum to `1.0`, even though the spec requires weights summing to `1.0`. Defaults are correct, but callers can instantiate a spec-invalid scorer.  
  Evidence: `app/services/evaluation/utility.py:36-38,104`

- There is no direct public helper for combining already-computed component scores, so Test 5 required a workaround rather than calling an official composite API.  
  Evidence: only `score()` is exposed for composition at `app/services/evaluation/utility.py:100-108`

- There is no direct public helper for computing `UPR` from `U_final` values inside the utility module. The closest implementation lives in the pipeline script, which is less isolated and currently mishandles `N=0`.  
  Evidence: `scripts/run_utility_pipeline.py:126-140`

- Empty-string scoring does not collapse all the way toward zero on the embedding side: `score("Some reasonable response.", "")` returned `U_embed=0.1702`. This does not trip the acceptance threshold, but it inflates the floor for degenerate responses.  
  Evidence: lack of blank-string special case in `app/services/evaluation/utility.py:62-70,100-108`; observed dynamically in Test 4

## 5. Coupling Problems

- The core utility module itself is reasonably isolated: `app/services/evaluation/utility.py` imports only stdlib at module import time and loads external ML libraries lazily.

- Testability is weaker than it needs to be because composite and dataset-level logic are not exposed as isolated helpers:
  - No `combine_scores(...)`-style helper in `app/services/evaluation/utility.py`
  - No `upr(...)` helper in `app/services/evaluation/utility.py`
  - As a result, Tests 5 and 6 must either duplicate logic or import `scripts/run_utility_pipeline.py`

- The existing non-audit test file is not isolated to the utility module. `tests/test_response_utility.py:15-19` imports `MockLLM`, `TestCase`, and `scripts.run_utility_pipeline`, so it is not suitable as a pure utility-module smoke suite.

- `app/api.py` instantiates `UtilityScorer()` at import time, which pulls heavy model loading into API module import rather than request-time or DI-time initialization. This is not a blocker for isolated utility testing, but it is a coupling/performance smell.  
  Evidence: `app/api.py:13-18`

## 6. Ready To Use?

**Verdict: no**

The core scorer is not ready to trust as the project’s authoritative utility metric because one of the three required metrics is implemented incorrectly (`U_bert` lacks baseline rescaling), score clamping is missing, and the dataset-level `N=0` path is incomplete.
