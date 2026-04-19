# Utility Evaluation Module — Handoff Note

**Author:** Anıl (with Perhat on the same sub-task)
**Scope:** Target LLM Querying + Utility Evaluation (Stages 4–5 of the pipeline)
**File:** `utility_pipeline.py`

---

## What this module does

Takes a dataset of `(idea, question)` pairs, queries the target LLM twice per
case — once with the raw prompt, once with the sanitized prompt — and computes
a composite utility score comparing the two responses.

```
TestCase(idea, question)
    │
    ├── P_raw = f"IDEA: {idea}\nQUESTION: {question}"
    │   └── LLM.query(P_raw) ──► R_raw
    │
    └── P_san = sanitizer(idea, question)       ← contract with Bilgehan/Erkam
        └── LLM.query(P_san) ──► R_san

    UtilityScorer.score(R_raw, R_san) ──► UtilityScore {
        u_embed   (Sentence-BERT cosine,        weight 0.5)
        u_bert    (BERTScore F1,                weight 0.3)
        u_rouge   (ROUGE-L F1,                  weight 0.2)
        u_final   (composite, weighted average)
        preserved (u_final ≥ τ where τ = 0.80)
    }
```

Aggregated across all N cases the reported number is the **Utility
Preservation Rate (UPR)**: fraction of cases where `preserved == True`.

---

## Contracts with other modules

**Sanitizer (Bilgehan, Erkam):** expose a callable with signature
```python
def sanitize(idea: str, question: str) -> str
```
that returns the full sanitized prompt string (including IDEA/QUESTION labels,
since we expect the prompt template to be symmetric with the raw path).

**Privacy evaluator (Buğra):** independent of this module. Operates on
`(idea, P_san)` — does NOT consume `R_raw` / `R_san`. We only share the
per-case result table so the final report can join privacy and utility
per-case.

**Dataset:** list of `TestCase(id, idea, question, domain)`. 50 per team
member, 250 total.

---

## What's working vs. stubbed

Working:
- Composite utility math (verified with self-tests)
- `MockLLM` for offline reproducible runs (keyword-themed, deterministic per prompt)
- Real metric path when `sentence-transformers`, `bert-score`, `rouge-score`
  are installed; graceful fallback to Jaccard/unigram-F1/LCS-F1 when not
- `OpenAILLM` wrapper (requires `openai` and `OPENAI_API_KEY`)
- Three mock sanitizers (`identity`, `garbage`, `realistic`) for end-to-end
  testing before the real sanitizer lands

Stubbed / to integrate:
- Real sanitizer from Bilgehan/Erkam → drop into the demo loop as the
  fourth entry
- Dataset of 250 cases (currently 3 sample cases in `SAMPLE_DATASET`)
- Per-case CSV export for the final report (trivial, not yet written)

---

## How to run

```bash
# zero-dependency fallback mode, offline, mock LLM
python utility_pipeline.py

# with real metrics (recommended)
pip install sentence-transformers bert-score rouge-score
python utility_pipeline.py

# with real target LLM (costs API calls)
pip install openai
export OPENAI_API_KEY=sk-...
# then edit demo() to swap MockLLM() for OpenAILLM(model="gpt-4o-mini")
```

Self-tests run automatically on every invocation; demo prints per-sanitizer
summaries and a first-case sample.

---

## Known caveats

1. **LLM non-determinism.** Mitigated by `temperature=0` in `OpenAILLM`. For
   tighter variance, query each prompt K=3 times and average response
   embeddings before scoring (at K× API cost).
2. **Prompt template symmetry.** `P_raw` and `P_san` must use the same
   surrounding template, otherwise we conflate sanitization effects with
   prompt-structure effects.
3. **BERTScore cost.** Uses `distilbert-base-uncased` for speed; batch all
   pairs into one `bert_score.score(...)` call for serious runs rather than
   per-case.
4. **τ = 0.80 is a policy choice.** Report should justify it or include a
   sensitivity sweep over τ ∈ {0.75, 0.80, 0.85}.

---

## What to ask the integrating LLM to do

1. Adapt the file to the existing project layout (imports, package structure).
2. Wire the real sanitizer in as a fourth entry in `demo()`.
3. Replace `SAMPLE_DATASET` with a loader that reads the team's 250-case
   dataset from wherever it lives (likely JSON).
4. Add a CSV writer that dumps one row per case with all component scores,
   so the privacy and utility tables can be joined downstream.
5. Do NOT restructure the scoring logic or the contracts without checking —
   those are agreed across the team.
