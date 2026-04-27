# CS475 Team 12 — Privacy-Preserving Local LLM Prompt Sanitizer

**Evaluating the Privacy–Utility Trade-off of a Local LLM Prompt Sanitizer**
for IP protection when using cloud LLMs.

Bilkent University · CS475 · Spring 2026
Team 12: Perhat Amanlyyev · Anıl Keskin · Buğra Malkara · Bilgehan Tuğcu · Erkam Uysal

---

## Repository layout

```
cs475/
├── README.md                       # this file
├── .env.example                    # OPENAI_API_KEY template
├── requirements.txt                # Python deps
│
├── src/                            # Local LLM sanitizer (Bilgehan + Erkam)
│   ├── sanitizer.py                #   Flask backend: POST /sanitize → Ollama (NDJSON stream)
│   ├── sanitizer_tester.html       #   standalone web UI for manual testing
│   └── README.md                   #   sanitizer-only run instructions
│
├── app/                            # Python package (Anıl + Perhat utility module)
│   ├── core/models.py              #   TestCase, RunResult dataclasses
│   └── services/
│       ├── evaluation/
│       │   ├── utility.py          #   UtilityScorer (composite U_final, slide 13)
│       │   └── privacy.py          #   privacy scoring glue (Buğra)
│       └── llm/
│           ├── base.py             #   LLMClient contract
│           ├── mock.py             #   MockLLM (offline, deterministic)
│           ├── openai_client.py    #   OpenAILLM target backend
│           └── ollama_client.py    #   OllamaLLM target backend (fully local)
│
├── scripts/
│   ├── run_utility_pipeline.py     # end-to-end orchestrator (incremental, resumable)
│   └── make_figures.py             # generates report figures from CSVs
│
├── data/anil.json                  # 50 proprietary idea/question pairs (Anıl's set)
├── tests/                          # unit tests
├── results/                        # CSVs + figures (gitignored, generated)
│   └── dry_run_3cases/             #   3-case dry-run CSVs from initial wiring test
│
├── report/                         # Final report — ACM 2-column LaTeX
│   ├── main.tex
│   └── refs.bib
│
└── docs/
    ├── MANUAL.md                   # detailed utility-module manual
    ├── audit_report.md             # internal audit of the utility module
    ├── figures/                    # diagrams reused across midterm/final
    ├── archive/                    # outdated artefacts kept for history
    │   ├── midterm_presentation_OUTDATED.html
    │   └── initial_data.json
    ├── handouts/                   # team-internal docs + the midterm slide PDF
    │   ├── Team12_Cs475_Slide.pdf  #   ← authoritative midterm slides
    │   ├── UTILITY_MODULE_HANDOFF.md
    │   ├── project_CS475_comprehensive_brief.md
    │   └── utility_pipeline.py     #   reference implementation snapshot
    └── papers/                     # related-work PDFs (DYNTEXT, Preempt, SentenceDP, …)
```

> **Legacy code in `app/` and `scripts/`:** files such as `app/api.py`,
> `app/main.py`, `app/services/sanitization/*`, `scripts/benchmark_quality.py`,
> and `scripts/visualize_tradeoff.py` predate the project's pivot from PII
> scrubbing to IP protection. They are intentionally kept to avoid breaking
> teammate integrations and are not used by the current pipeline.

---

## Running end-to-end (fully local — no API key)

Prereqs: macOS or Linux · ~8 GB free disk · ~12 GB free RAM.

### 1. Ollama + models

```bash
brew install ollama                           # or curl -fsSL https://ollama.com/install.sh | sh
ollama serve &                                # leave running
ollama pull gemma3:4b                         # sanitizer model (~3.3 GB)
ollama pull llama3.2:3b                       # target LLM   (~2.0 GB)
```

### 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Flask sanitizer backend

```bash
python src/sanitizer.py &                     # listens on http://127.0.0.1:5174
```

### 4. Run the utility pipeline

The orchestrator runs each requested sanitizer over the dataset, scores
every case with the composite metric `U_final = 0.5·U_embed +
0.3·U_bert + 0.2·U_rouge`, and writes per-sanitizer CSVs.

**Per-case incremental save**: every case is appended to its CSV the
moment it finishes, so Ctrl-C / kill leaves valid partial data.
Re-running the same command **resumes** from the last completed
`case_id`.

```bash
# Full run (all 4 sanitizers: identity, garbage, realistic, local_llm)
python scripts/run_utility_pipeline.py \
    --data data/anil.json \
    --llm ollama --llm-model llama3.2:3b \
    --use-local-sanitizer --san-model gemma3:4b \
    --out results/utility_results.csv

# Run only specific sanitizers (useful for resuming or PC-thermal management)
python scripts/run_utility_pipeline.py --data data/anil.json \
    --llm ollama --llm-model llama3.2:3b \
    --sanitizers realistic --out results/utility_results.csv

python scripts/run_utility_pipeline.py --data data/anil.json \
    --llm ollama --llm-model llama3.2:3b \
    --use-local-sanitizer --san-model gemma3:4b \
    --sanitizers local_llm --out results/utility_results.csv

# Smoke run (3 cases) to verify wiring
python scripts/run_utility_pipeline.py --data data/anil.json \
    --llm ollama --llm-model llama3.2:3b \
    --use-local-sanitizer --san-model gemma3:4b \
    --limit 3 --out results/utility_results.csv
```

Output: `results/utility_results_{identity,garbage,realistic,local_llm}.csv`.

### 4a. Merge the full 250-case dataset

```bash
python3 scripts/prepare_merged_dataset.py
```

This writes `data/merged.json` from the source datasets currently present in
`data/`.

### 4b. Add a curated fifth sanitizer case

If you want a deterministic human-authored/API-like baseline instead of the
local Flask sanitizer, first generate curated sanitized prompts:

```bash
python3 scripts/generate_manual_curated_dataset.py
```

Then include them in the evaluation run:

```bash
python3 scripts/run_utility_pipeline.py \
    --data data/merged.json \
    --llm mock \
    --precomputed-sanitized data/merged_manual_curated.json \
    --sanitizers identity garbage realistic manual_curated \
    --out results/utility_results.csv
```

### 5. Generate report figures

```bash
python scripts/make_figures.py --results-dir results \
    [--privacy-csv path/to/bugra_privacy.csv]
```

Produces:
- `results/fig_component_means.png`
- `results/fig_upr_by_sanitizer.png`
- `results/fig_ufinal_hist.png`
- `results/fig_tradeoff_scatter.png` (only if a privacy CSV is provided)
- `results/summary.csv`

---

## Running with OpenAI as the target LLM

Put `OPENAI_API_KEY=sk-...` in `.env`, then pass `--llm openai`:

```bash
python scripts/run_utility_pipeline.py \
    --data data/anil.json --llm openai --llm-model gpt-4o-mini \
    --use-local-sanitizer --san-model gemma3:4b \
    --out results/utility_results.csv
```

This matches the slides' framing (the "target" LLM is the cloud
provider whose IP exposure we are mitigating) and runs much faster
than fully local.

## Smoke test (no Ollama, no API key)

```bash
python scripts/run_utility_pipeline.py --data data/anil.json
```

Uses `MockLLM` as the target. Verifies pipeline wiring only — the
numbers are not meaningful for the report.

---

## Local LLM Sanitizer: Manual Run Instructions

### 1. Set up Python virtual environment

In the root `cs475` directory:

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

> **Note if python command is not found:** If `python` is not found, try using `python3` instead.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

If you add new dependencies, update `requirements.txt`:

```bash
pip freeze > requirements.txt
```

### 3. Run the sanitizer backend

From inside the `cs475/src` directory:

```bash
python sanitizer.py
```

This starts the Flask backend at http://127.0.0.1:5174

### 4. Run the frontend

Open `src/sanitizer_tester.html` in your browser. For best results, right-click and select "Open with Live Server" (you may need the VS Code Live Server extension).

### 5. Download a model in Ollama

You must have a model downloaded for the sanitizer to use. For example:

```bash
ollama pull gemma4:e4b
# Or any other instruction-tuned model. See Ollama's website for options.
```

### 6. Ensure Ollama is running and accessible

In a separate terminal:

```bash
ollama serve
```

> On macOS, `ollama serve` may run automatically when you pull a model or use Ollama.

### Additional notes

- **CORS issues:** You may need to set the environment variable `OLLAMA_ORIGINS=*` to allow web requests from the browser to reach Ollama. On Windows, set this via the System Environment Variables dialog. Add a new environment variable, set the `name` field as OLLAMA_ORIGINS, and the `value` field as `*`. On macOS/Linux, it may work out of the box. If not, you can run:
    ```bash
    export OLLAMA_ORIGINS="*"
    ```


---

## Final report and slides

- `report/main.tex` — ACM 2-column LaTeX, compilable on Overleaf with
    the `acmart` template. Figures are pulled from `results/` by relative
    path; bibliography is in `report/refs.bib`.
- The authoritative midterm slides are `docs/handouts/Team12_Cs475_Slide.pdf`.
- `docs/archive/midterm_presentation_OUTDATED.html` is kept for history
    but is **not** used as a source for the final deliverables.
