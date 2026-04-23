# Utility Evaluation Module — Manual

**Owner:** Anıl + Perhat
**Scope:** Target LLM querying + multi-metric utility scoring (slides 9–14)
**Project:** *Evaluating the Privacy-Utility Trade-off of a Local LLM Prompt Sanitizer* (CS475, Team 12)

---

## 1. What this module does

Given a dataset of `(idea, question)` test cases, for each case we:

1. Build `P_raw = "IDEA: {idea}\nQUESTION: {question}"`
2. Build `P_san` by calling a sanitizer (Bilgehan/Erkam's local LLM when ready; a mock stand-in now)
3. Query the target LLM twice: `R_raw = LLM(P_raw)`, `R_san = LLM(P_san)`
4. Score `R_raw` vs `R_san` with **three** metrics and combine:
   ```
   U_final = 0.5·U_embed + 0.3·U_bert + 0.2·U_rouge
   ```
5. Flag the case as *preserved* when `U_final ≥ τ` (τ = 0.80)
6. Report the **Utility Preservation Rate** (UPR) = fraction of preserved cases

This is the exact definition from slide 13. Nothing else.

---

## 2. Layout

```
app/
  core/models.py                    TestCase, RunResult dataclasses
  services/
    evaluation/utility.py           UtilityScorer (the scoring core)
    llm/base.py                     LLMClient abstract contract
    llm/mock.py                     MockLLM (offline, deterministic)
    llm/openai_client.py            OpenAILLM (real API)

scripts/
  run_utility_pipeline.py           End-to-end orchestrator (this is what you run)

tests/
  test_response_utility.py          5 unit tests — scoring + pipeline glue

data/
  anil.json                         Your 50 test cases (currently 3 samples)

.env.example                        Copy to .env and put the API key here
requirements.txt                    Python deps
```

Files from the old PII-era code (`app/services/sanitization/*`, `scripts/benchmark_quality.py`, `scripts/visualize_tradeoff.py`) still exist but are **not** part of this module. They were used before the scope changed to IP protection and are left in place to avoid breaking anything else in the repo.

---

## 3. Install

```bash
cd "/Users/anil/Desktop/AntiGravity/Privacy Preserving"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The heavy deps are `sentence-transformers`, `bert-score`, `rouge-score`. Real utility evaluation now requires those libraries to load successfully; if you intentionally want the old lightweight approximations (Jaccard / unigram-F1 / LCS-F1) for smoke testing only, run the pipeline with `--no-real-metrics`.

---

## 4. Running it

### Offline (no API key, mock LLM) — use this first

```bash
python3 scripts/run_utility_pipeline.py --data data/anil.json
```

Tests three mock sanitizers (identity / garbage / realistic) to prove the pipeline wiring. Writes per-case CSV files you can open in Excel.

**Expected sanity results** (these numbers are how you know the pipeline is wired correctly):

| Sanitizer | Expected `U_final` | Expected UPR | Why |
|---|---|---|---|
| identity  | ~1.00 | 100% | `P_raw == P_san`, so `R_raw == R_san` |
| garbage   | ~0.05–0.10 | 0% | unrelated prompt → unrelated response |
| realistic | ~0.85–0.95 | 80–100% | light keyword swaps → similar-but-not-identical responses |

If `identity` is not ~1.0 → the MockLLM is non-deterministic (bug).
If `garbage` is ≥ 0.5 → U_embed is lying (bug).

### With the real API

1. Copy the template and drop in your key:
   ```bash
   cp .env.example .env
   # edit .env, set OPENAI_API_KEY=sk-...
   ```
2. Run:
   ```bash
   python3 scripts/run_utility_pipeline.py --data data/anil.json --llm openai
   ```

Cost estimate: 3 sanitizers × 50 cases × 2 queries × gpt-4o-mini ≈ well under \$0.10. Full 250-case run across the team is still under \$1.

### Running only against your dataset

```bash
python3 scripts/run_utility_pipeline.py --data data/anil.json data/perhat.json data/bugra.json
```

All `--data` files are concatenated.

### Unit tests

```bash
python3 tests/test_response_utility.py
```

Five fast tests — no LLM, no network. They verify: identical strings score ~1.0, disjoint strings score ~0.0, the weighted aggregate formula is correct, and the pipeline glue works end-to-end.

---

## 5. What to expect from each teammate

The whole project only works when these three streams meet. Until they do, we run with mocks.

### Bilgehan + Erkam — Local Sanitization (slides 6–8)

**What they owe us:** a callable with this exact signature:

```python
def sanitize(idea: str, question: str) -> str: ...
```

It should return a single string (the sanitized prompt) — typically `"IDEA: ...\nQUESTION: ..."`. It must be **deterministic** for a given input (otherwise the same test case gives different scores across runs — slide 8's known limitation).

**When they ship:** import their function in `scripts/run_utility_pipeline.py` and add it to the loop alongside `sanitizer_identity` / `sanitizer_garbage` / `sanitizer_realistic`. That's a one-line change.

**What we expect their numbers to look like:** `U_final` somewhere between the `garbage` floor (~0.05) and the `identity` ceiling (~1.0). If their sanitizer is doing its job, we should see `U_final` around **0.75–0.90** (preserves usefulness) AND a high privacy score from Buğra's module (hides the IP). That's the Pareto-optimal region on slide 14.

### Buğra — Privacy Evaluation (slides 15–19)

**What he owes us:** a per-case privacy score. His output should be a CSV (or JSON) with at least `case_id, privacy_final` so we can join on `case_id` with our `utility_results_*.csv`.

**When he ships:** we don't call his code. We merge his CSV with ours in pandas and produce the scatter plot for slide 14 / final report:

```python
import pandas as pd
util = pd.read_csv("utility_results_realistic.csv")
priv = pd.read_csv("privacy_results.csv")     # from Buğra
both = util.merge(priv, on="case_id")
both.plot.scatter(x="privacy_final", y="u_final")
```

**What we expect his numbers to look like:** per slide 18, ~25 for poor sanitization, ~65 for good sanitization.

### Dataset (all five of us)

250 cases total, 50 each. Format (see `data/anil.json` for the schema):

```json
[
  {"id": "anil-001", "idea": "...", "question": "...", "domain": "food"}
]
```

- `id` must be unique across the team. Prefix with your name so there are no collisions.
- `idea` = 3–6 sentences of proprietary startup description
- `question` = a specific, answerable question about the idea
- `domain` = freeform tag (food, health, agri, ...) — useful for grouped analysis in the report

**Anıl's work remaining:** 47 more cases to write in `data/anil.json`.

---

## 6. What to expect from our implementation

### Numbers on a real run

With Bilgehan/Erkam's real sanitizer + OpenAI gpt-4o-mini at temperature=0, the project should produce roughly:

| Metric | Poor sanitization | Good sanitization |
|---|---|---|
| `mean_u_embed` | 0.60–0.75 | 0.85–0.95 |
| `mean_u_bert` | 0.55–0.70 | 0.80–0.92 |
| `mean_u_rouge` | 0.25–0.45 | 0.50–0.75 |
| `mean_u_final` | 0.55–0.70 | 0.80–0.90 |
| UPR | 0–30% | 60–90% |

These are rough bands, not a prediction. The `U_rouge` column is always the lowest of the three — that is expected and why it has the smallest weight (0.2).

### What it proves for the final report

- **UPR ≥ 80%** at a given sanitizer setting means "the sanitizer preserves LLM usefulness on 4 out of 5 prompts." Paired with Buğra's privacy score, that's one point on the trade-off curve.
- Sweeping over different sanitizer prompts/intensities gives a set of `(privacy, utility)` points → that's slide 14's decision surface, and the main deliverable.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: sentence_transformers` | venv not activated or deps not installed | `source .venv/bin/activate && pip install -r requirements.txt` |
| `openai.AuthenticationError` | missing/invalid key | check `.env`, or export `OPENAI_API_KEY=sk-...` in the shell |
| `identity` sanitizer scores < 0.99 | MockLLM non-determinism, or tokenizer weirdness | check `app/services/llm/mock.py` — `hash(prompt)+seed` must be the ONLY source of variation |
| `U_embed` and `U_bert` near 1.0 but `U_rouge` near 0.0 | LLM paraphrased the same meaning in very different words | not a bug — multi-metric is doing its job (slide 11 motivation) |
| `.env` not picked up | running from wrong directory, or `python-dotenv` not installed | run from project root; `pip install python-dotenv` |
| Very slow first run | sentence-transformers + bert-score are downloading models (~500 MB) | one-time; subsequent runs are fast |
| Commit-by-accident risk | `.env` with real key | add `.env` to `.gitignore` **before** editing it |

---

## 8. Milestone checklist (this module only)

- [x] `UtilityScorer` implementing slide 13's composite formula
- [x] `MockLLM` + `OpenAILLM` with identical `query(prompt) -> str` interface
- [x] `TestCase` / `RunResult` dataclasses
- [x] Orchestrator with CSV export keyed by `case_id` (for joining with Buğra)
- [x] 5-test unit suite covering scoring + pipeline glue
- [x] `.env.example` + `load_dotenv()` for key management
- [ ] 47 more cases in `data/anil.json` (Anıl)
- [ ] Swap real sanitizer into the loop (when Bilgehan/Erkam ship)
- [ ] Join privacy + utility CSVs for slide-14 scatter (when Buğra ships)
- [ ] Full 250-case run on OpenAI, checked into `results/`
