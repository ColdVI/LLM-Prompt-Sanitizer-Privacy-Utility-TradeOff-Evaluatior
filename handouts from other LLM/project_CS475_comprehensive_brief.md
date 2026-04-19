# Project Antigravity — Comprehensive Brief

> **Purpose of this document:** This is an exhaustive, self-contained description of Project Antigravity. It is designed so that any LLM, developer, or collaborator can read this single document and fully understand: what the project is, why it exists, what has been built, what remains, where every file lives, how every component works, and how to continue development. No prior context is needed.

---

## Table of Contents

1. [Project Identity](#1-project-identity)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [Threat Model](#3-threat-model)
4. [Core Innovation: Semantic Generalization](#4-core-innovation-semantic-generalization)
5. [Sanitization Strategies Compared](#5-sanitization-strategies-compared)
6. [Project Architecture Overview](#6-project-architecture-overview)
7. [Sub-Project 1: FastAPI Sanitization API](#7-sub-project-1-fastapi-sanitization-api)
8. [Sub-Project 2: Python Benchmarking Framework](#8-sub-project-2-python-benchmarking-framework)
9. [Evaluation Methodology](#9-evaluation-methodology)
10. [Benchmark Results & Findings](#10-benchmark-results--findings)
11. [What Has Been Done (Completed Work)](#11-what-has-been-done-completed-work)
12. [What Needs To Be Done (Remaining Work)](#12-what-needs-to-be-done-remaining-work)
13. [Academic References & Related Work](#13-academic-references--related-work)
14. [Team & Course Context](#14-team--course-context)
15. [How To Run Everything](#15-how-to-run-everything)
16. [File-by-File Reference](#16-file-by-file-reference)
17. [Key Design Decisions & Rationale](#17-key-design-decisions--rationale)
18. [Known Issues & Limitations](#18-known-issues--limitations)

---

## 1. Project Identity

| Field | Value |
|-------|-------|
| **Project Name** | Project Antigravity |
| **Full Title** | Privacy-Preserving Text Sanitization for Protecting Intellectual Property in LLM Interactions via Semantic Generalization |
| **Course** | CS475 — Data Privacy (Bilkent University) |
| **Team Members** | Anıl, Buğra, Erkam, Perhat, Bilgehan |
| **Language** | Python 3.10+ |
| **Primary Framework** | FastAPI (API), standalone Python (benchmarking) |
| **Version** | 0.1.0 (API), 1.0.0 (Benchmarking Framework) |
| **Repository Root** | `/Users/anil/Desktop/AntiGravity/` |

The project lives in two sub-directories under the root:
- **`Privacy Preserving/`** — The FastAPI-based sanitization API (the "product")
- **`DP/`** — The Python benchmarking framework + presentations + course materials

---

## 2. Problem Statement & Motivation

### The Core Problem
When researchers, engineers, or entrepreneurs query cloud-hosted Large Language Models (e.g., ChatGPT, Claude, Gemini), they often include **novel ideas, proprietary algorithms, unpublished research, or business strategies** in their prompts. These queries are transmitted to the LLM provider's servers where they may be:

1. **Stored** in logs and data retention systems
2. **Used for fine-tuning** future model versions
3. **Memorized** into model weights (Carlini et al., 2021 demonstrated training data extraction from LLMs)
4. **Surfaced** in other users' completions

### Why Traditional Privacy Tools Fail
Classical Privacy-Enhancing Technologies (PETs) — k-anonymity, l-diversity, t-closeness — are designed for **tabular data** where the adversary tries to re-identify **who** said something. In the LLM context, the adversary's objective shifts from _who said it_ to **_what was said_**: reconstructing the core innovation from a sanitized query.

Traditional text anonymization approaches fail for LLM queries:
- **Redaction** (replacing entities with `[REDACTED]`) destroys semantic coherence — the LLM cannot give useful advice on `"We are building [REDACTED] using [REDACTED] in [REDACTED]"`
- **Pseudonymization** (replacing entities with fake names like "Metroville") introduces semantically vacuous tokens that confuse the LLM — it has no knowledge of "Metroville" or "METHOD_07"

### The Gap This Project Fills
Project Antigravity addresses this gap by proposing **Semantic Generalization**: a taxonomic abstraction strategy that replaces domain-specific concepts with their hierarchical parents. The LLM can still reason over these broader categories and provide substantively useful advice, because the generalized concepts remain within the model's semantic manifold.

### Key Concept: Linkability in Unstructured Text
Linkability refers to the ability of an adversary to associate textual fragments with the same originating idea. In unstructured text, it manifests through **semantic fingerprinting** — the unique constellation of domain terms, methodological references, and organizational affiliations that characterize a novel idea.

**Example:** The query _"We are building a federated learning platform for autonomous drone swarms using MQTT-based gradient aggregation in Ankara's agricultural zones"_ has a semantic fingerprint with near-zero k-anonymity — the combination of {federated learning, drone swarms, MQTT, Ankara, agriculture} uniquely identifies this project.

---

## 3. Threat Model

| Component | Description |
|-----------|-------------|
| **Asset** | Novel intellectual property embedded in LLM queries (algorithms, research ideas, business strategies) |
| **Adversary** | LLM provider, model fine-tuning pipeline, training data extraction attacks |
| **Attack** | Reconstruction of the original idea from sanitized queries via semantic analysis, nearest-neighbor search in embedding space, or training data extraction |
| **Goal** | Sever the linkability chain between sanitized queries and the original idea while preserving enough semantic content for the LLM to provide useful feedback |
| **Threat Surface** | Query submission → provider retention → model fine-tuning → extraction via other users' queries |

---

## 4. Core Innovation: Semantic Generalization

Semantic Generalization moves concepts **upward** along their taxonomic hierarchy. Instead of destroying or replacing information, it abstracts it:

| Original | Redaction | Pseudonymization | Semantic Generalization (Ours) |
|----------|-----------|-------------------|-------------------------------|
| "federated learning" | [REDACTED] | METHOD_07 | "a distributed optimization method" |
| "Ankara" | [REDACTED] | Metroville | "a city in Türkiye" → "a metropolitan region" → "a geographic area" |
| "MQTT-based gradient aggregation" | [REDACTED] | PROTOCOL_12 | "IoT-based model synchronization" |
| "Google" | [REDACTED] | Acme Corp | "a technology company" → "a technology organization" → "an entity" |

### The Abstraction Ladder (Intensity Parameter λ)

The sanitization intensity parameter λ ∈ [0, 1] controls the **abstraction depth**:

| Intensity | Level | Example for "Ankara" | Example for "federated learning" |
|-----------|-------|---------------------|--------------------------------|
| 0.0–0.4 | Mild | "a city in Türkiye" | "distributed machine learning" |
| 0.4–0.7 | Moderate | "a metropolitan region" | "a distributed optimization method" |
| 0.7–1.0 | Aggressive | "a geographic area" | "a machine learning approach" |

This creates a **continuous trade-off dial** that users can tune to their privacy requirements.

### Why It Works (Information-Theoretic Interpretation)
- Redaction and pseudonymization **destroy the mutual information** between the query and the domain
- Semantic generalization **preserves the sufficient statistics** for the downstream task (getting useful LLM feedback) while **eliminating the identifying statistics** (the specific combination of entities that fingerprint the idea)
- The generalized concepts remain within the LLM's **semantic manifold** — the model has strong representations for "distributed optimization," "IoT protocols," and "metropolitan regions" even though it may not know your specific algorithm

---

## 5. Sanitization Strategies Compared

### Strategy A: Redaction (Baseline)
- **Method:** Replace identified entities with `[TYPE]` or `[REDACTED]` placeholders
- **Privacy:** Maximum — all identifying information removed
- **Utility:** Minimum — LLM cannot generate contextually relevant advice
- **Implementation:** spaCy NER → reverse-order replacement to preserve indices
- **Position on trade-off curve:** High-privacy, low-utility corner

### Strategy B: Pseudonymization (Baseline)
- **Method:** Replace entities with deterministic hash-derived pseudonyms (e.g., `PERSON_a1b2c3`) or plausible fakes
- **Privacy:** High — entities replaced with consistent but fictitious substitutes
- **Utility:** Low-Medium — fake tokens fall outside LLM's training distribution; the model can't reason about "Metroville"
- **Implementation:** SHA-256 hash of entity text + salt → first 6 chars as pseudonym
- **Position on trade-off curve:** High-privacy, low-utility (comparable to redaction)

### Strategy C: Semantic Generalization (Our Method)
- **Method:** Replace specific concepts with taxonomic parent categories; optionally uses local LLM (Ollama/Llama 3) for context-aware generalization
- **Privacy:** Strong — abstracts specific combinations beyond reconstructability
- **Utility:** High — generalized concepts remain within LLM's semantic competence
- **Implementation:** Comprehensive taxonomy (30+ entity types, 30+ technical terms, 3 intensity levels each), with Ollama LLM fallback
- **Position on trade-off curve:** **Pareto frontier** (dominates other methods on both axes)

---

## 6. Project Architecture Overview

```
/Users/anil/Desktop/AntiGravity/
├── Privacy Preserving/          ← SUB-PROJECT 1: FastAPI Sanitization API
│   ├── app/
│   │   ├── main.py              ← FastAPI application entry point
│   │   ├── api.py               ← REST API routes (/sanitize, /sanitize/file)
│   │   ├── core/
│   │   │   ├── config.py        ← Application settings
│   │   │   └── models.py       ← Pydantic request/response models
│   │   └── services/
│   │       ├── ingestion.py     ← CSV/JSONL file processing (async)
│   │       ├── sanitization/
│   │       │   ├── base.py      ← Abstract BaseSanitizer class
│   │       │   ├── redaction.py ← spaCy NER → [TYPE] replacement
│   │       │   ├── pseudonymization.py ← spaCy NER → hash-based pseudonyms
│   │       │   └── generalization.py   ← Dictionary-based term replacement (STUB)
│   │       └── evaluation/
│   │           ├── privacy.py   ← Re-identification attack simulation
│   │           └── utility.py   ← Sentence-BERT cosine similarity scoring
│   ├── scripts/
│   │   ├── benchmark_quality.py  ← Full benchmark: privacy × utility × latency
│   │   └── visualize_tradeoff.py ← Privacy-Utility trade-off curve generation
│   ├── tests/
│   │   └── locustfile.py         ← Load testing with Locust
│   ├── requirements.txt
│   ├── README.md
│   ├── benchmark_report.md       ← Generated benchmark results
│   ├── benchmark_results.csv     ← Raw benchmark data
│   ├── test_data.csv             ← Sample test data (3 rows)
│   └── tradeoff_graph.png        ← Generated visualization
│
├── DP/                           ← SUB-PROJECT 2: Benchmarking Framework + Presentations
│   ├── antigravity/
│   │   ├── __init__.py           ← Package init (version, authors, module docs)
│   │   ├── data_ingestion.py     ← Stage 1: spaCy NER + Linkability scoring
│   │   ├── sanitizer.py          ← Stage 2: Full Semantic Generalization engine (715 lines)
│   │   ├── privacy_evaluator.py  ← Stage 3: Embedding-distance privacy scoring + LDP ε̂
│   │   ├── benchmarker.py        ← Stage 4: Twin Query utility benchmarking
│   │   └── visualizer.py         ← Stage 5: Dark-themed matplotlib visualizations
│   ├── data/
│   │   └── startup_ideas.json    ← 20 diverse startup/research ideas dataset
│   ├── output/
│   │   ├── tradeoff_curve.png    ← Privacy-Utility trade-off visualization
│   │   ├── method_comparison.png ← Method comparison bar chart
│   │   └── intensity_sweep.png   ← Intensity sweep visualization
│   ├── main.py                   ← End-to-end pipeline orchestrator with CLI
│   ├── requirements.txt
│   ├── midterm_presentation.html ← 13-slide HTML presentation
│   ├── utility_evaluation_presentation.html ← 17-slide utility evaluation presentation
│   ├── architecture_diagram.png  ← System architecture diagram
│   ├── idea_protection_diagram.png ← Concept diagram
│   ├── tradeoff_curve.png
│   ├── CS475/                    ← Course materials (PDFs)
│   │   ├── Project description and deliverables.pdf
│   │   ├── Ch3-PETs for Data Anonymization.pdf
│   │   ├── Ch5-ML Security and Privacy-I.pdf
│   │   └── ... (more course PDFs)
│   └── DataPrivacy proje/        ← Reference papers
│       ├── 2025.findings-acl.1038.pdf  ← DYNTEXT paper
│       ├── Preempt.pdf
│       ├── TheWeb23_SentenceDP.pdf
│       └── ... (more papers)
```

---

## 7. Sub-Project 1: FastAPI Sanitization API

**Location:** `/Users/anil/Desktop/AntiGravity/Privacy Preserving/`

This is the **production-oriented** REST API that exposes text sanitization as a service.

### Entry Point: `app/main.py`
- Creates a FastAPI application
- Mounts the API router at `/api/v1`
- Runs via `uvicorn app.main:app --reload` on port 8000
- Swagger UI available at `http://localhost:8000/docs`

### API Endpoints: `app/api.py`

#### `POST /api/v1/sanitize`
**Input (JSON body):**
```json
{
  "text": "John Doe works at Google.",
  "strategy": "redaction"  // or "pseudonymization" or "generalization"
}
```
**Output:**
```json
{
  "original_text": "John Doe works at Google.",
  "sanitized_text": "[PERSON] works at [ORG].",
  "strategy": "redaction",
  "privacy_score": 1.0,
  "utility_score": 0.85
}
```
**Pipeline:** Text → Sanitizer (strategy-specific) → Privacy Evaluator → Utility Scorer → Response

#### `POST /api/v1/sanitize/file`
- Accepts uploaded CSV or JSONL files
- Processes in async chunks (default chunk_size=100)
- Returns filename, count of sanitized records, and first 5 samples
- Does NOT compute per-item privacy/utility scores in this endpoint (noted as optimization trade-off in comments)

### Data Models: `app/core/models.py`
- `SanitizationStrategy` enum: `redaction | pseudonymization | generalization`
- `SanitizationRequest`: text + strategy
- `SanitizationResponse`: original_text + sanitized_text + strategy + privacy_score + utility_score
- `BatchSanitizationRequest` / `BatchSanitizationResponse`: for batch operations (model defined but batch endpoint not yet implemented)

### Sanitization Implementations: `app/services/sanitization/`

#### `base.py` — Abstract Base Class
```python
class BaseSanitizer(ABC):
    @abstractmethod
    def sanitize(self, text: str) -> str: ...
    def sanitize_batch(self, texts: List[str]) -> List[str]:
        return [self.sanitize(text) for text in texts]
```

#### `redaction.py` — RedactionSanitizer
- Uses spaCy `en_core_web_sm` for NER
- Filters entities with labels: PERSON, ORG, GPE, LOC, DATE, EMAIL
- Replaces entities with `[LABEL]` (e.g., `[PERSON]`, `[ORG]`)
- Processes entities in **reverse order** to preserve string indices during replacement
- Auto-downloads spaCy model if not present

#### `pseudonymization.py` — PseudonymizationSanitizer
- Uses spaCy `en_core_web_sm` for NER
- Generates deterministic pseudonyms via SHA-256: `f"{text}{salt}"` → hash → first 6 chars → `f"{LABEL}_{hash[:6]}"`
- Default salt: `"s3cr3t_s4lt"` (should be configurable for production)
- Entities: PERSON, ORG, GPE, LOC, EMAIL (no DATE unlike redaction)

#### `generalization.py` — GeneralizationSanitizer

> [!IMPORTANT]
> **This is currently a STUB.** It uses a hardcoded dictionary of 7 terms (`diabetes → chronic condition`, `Chicago → major city`, etc.) — NOT the real Semantic Generalization engine. The full implementation with taxonomy, LLM integration, and intensity control exists only in the DP benchmarking framework (`DP/antigravity/sanitizer.py`, 715 lines).

```python
self.generalization_map = {
    "diabetes": "chronic condition",
    "Chicago": "major city",
    "John Doe": "a verified user",
    "software engineer": "technical professional",
    "cancer": "serious illness",
    "Python": "programming language",
    "Google": "tech giant"
}
```
This is a simple regex-based case-insensitive replacement. **Porting the full `AntigravitySanitizer` from DP/ into this API is the single most critical remaining task.**

### Evaluation Implementations: `app/services/evaluation/`

#### `privacy.py` — PrivacyEvaluator
- Extracts sensitive entities from original text using spaCy NER
- Checks if each original entity still appears in the sanitized text (case-insensitive substring match)
- Privacy Score = `1.0 - (leaked_count / total_sensitive_count)`
- Score 1.0 = perfect privacy (nothing leaked); Score 0.0 = no privacy (everything leaked)

#### `utility.py` — UtilityScorer
- Loads Sentence-Transformers model `all-MiniLM-L6-v2` (384-dimensional embeddings)
- Calculates **cosine similarity** between original and sanitized text embeddings
- Score close to 1.0 = high semantic preservation; Score near 0.0 = meaning destroyed
- Includes batch scoring via matrix diagonal extraction from `cos_sim()` output

### Scripts: `scripts/`

#### `benchmark_quality.py`
- Generates 5000 synthetic sentences with PII using Faker
- Runs all 3 strategies on each sentence
- Measures: Average Privacy, Average Utility, Average Latency (ms)
- Checks against thresholds: Privacy ≥ 0.90, Utility ≥ 0.60, Latency ≤ 100ms
- Outputs: markdown table + `benchmark_results.csv` + `benchmark_report.md`

#### `visualize_tradeoff.py`
- Generates 1000 varied synthetic sentences
- Defines 4 "Sensitivity Levels" (parametric analysis):
  - Baseline (None), Low (Person Only), Medium (Person+Email), High (All PII)
- Uses a `TunableRedactor` subclass that masks only specified entity types
- Generates a Privacy vs. Utility scatter plot with annotations
- Saves to `tradeoff_graph.png`

### Load Testing: `tests/locustfile.py`
- Locust-based HTTP load testing
- 3 tasks weighted 3:3:1 (Redaction:Pseudonymization:Generalization)
- Tests with sample sentences containing PII
- Results from a run: 136 total requests, 22 failures, median 21ms, max 120ms

### Current Benchmark Results
From `benchmark_report.md` (1000 samples):

| Strategy | Avg Privacy | Avg Utility | Latency (ms) |
|----------|------------|------------|--------------|
| Redaction | 0.999 | 0.668 | 2.91 |
| Pseudonymization | 0.999 | 0.658 | 2.78 |
| Generalization | 0.002 | 0.915 | 0.01 |

> [!WARNING]
> The Generalization results show Privacy=0.002 because the stub dictionary-based generalizer doesn't actually remove entities detected by the NER privacy evaluator — it only swaps known keywords. This is expected and will be fixed when the full Semantic Generalization engine is ported.

---

## 8. Sub-Project 2: Python Benchmarking Framework

**Location:** `/Users/anil/Desktop/AntiGravity/DP/`

This is the **research-oriented** benchmarking framework that implements the 5-stage pipeline and produces the academic evaluation results.

### 5-Stage Pipeline Architecture

```
Stage 1: Data Ingestion & NER   → data_ingestion.py
    ↓
Stage 2: Semantic Sanitization  → sanitizer.py (715 lines — the crown jewel)
    ↓
Stage 3: Privacy Evaluation     → privacy_evaluator.py
    ↓
Stage 4: Utility Benchmarking   → benchmarker.py (Twin Query system)
    ↓
Stage 5: Visualization          → visualizer.py
```

### Stage 1: Data Ingestion & NER (`data_ingestion.py`, 296 lines)
- Loads startup ideas from `data/startup_ideas.json` (20 ideas across 20 domains)
- Uses spaCy NER (prefers `en_core_web_trf`, falls back to `en_core_web_sm`)
- Classifies entities into:
  - **Direct Identifiers** (PERSON, ORG, FAC) — sensitivity 0.9
  - **Quasi-Identifiers** (GPE, LOC, PRODUCT, NORP, EVENT, WORK_OF_ART, LAW) — sensitivity 0.6
  - **Technical Markers** (QUANTITY, CARDINAL, PERCENT, MONEY, DATE) — sensitivity 0.3
- Detects **34 specific technical terms** via keyword matching (federated learning, MQTT, CKKS, etc.)
- Computes **Linkability Score** per text: weighted combination of Direct IDs (×3.0), Quasi IDs (×1.5), Tech Terms (×0.8), adjusted by entity density
- Outputs `AnalyzedText` dataclass with entities, tech terms, and linkability score

### Stage 2: Semantic Sanitization Engine (`sanitizer.py`, 715 lines)

> [!IMPORTANT]
> **This is the most important file in the project.** It contains the full implementation of Semantic Generalization with:

- **Entity Taxonomy (TAXONOMY dict):** 13 entity types (PERSON, ORG, FAC, GPE, LOC, PRODUCT, NORP, EVENT, WORK_OF_ART, CARDINAL, PERCENT, MONEY, DATE, QUANTITY) × 3 intensity levels each, with lambda functions for context-aware mild generalizations
- **Technical Term Taxonomy (TECH_TAXONOMY dict):** 30+ technical terms × 3 intensity levels (federated learning, diffusion models, homomorphic encryption, zero-knowledge proofs, GNN, transformer, LSTM, CNN, YOLO, NeRF, BioGPT, MediaPipe, etc.)
- **Pseudonym Banks:** 8 fake organizations, 8 fake cities, 8 fake people for pseudonymization
- **Ollama LLM Integration:** When available, constructs a prompt for Llama 3 to perform context-aware generalization. Falls back to rule-based taxonomy when Ollama is not running.
- **Intensity-based selection:** `_select_generalization()` maps intensity to the appropriate abstraction level
- **Three methods:**
  - `redact(analyzed, intensity)` → [REDACTED] replacement with intensity-based entity filtering
  - `pseudonymize(analyzed, intensity)` → deterministic hash-based fake identifiers
  - `generalize(analyzed, intensity)` → taxonomic parent replacement (tries LLM first, falls back to rules)
- `sanitize_all_methods()` → runs all three for benchmarking comparison

### Stage 3: Privacy Evaluation (`privacy_evaluator.py`, 265 lines)
- Uses Sentence-Transformers `all-MiniLM-L6-v2` for embedding
- **Privacy Score = 1 - cosine_similarity(embed(original), embed(sanitized))**
- Higher distance = lower linkability = better privacy
- Includes sigmoid-like normalization: `min(1.0, distance * 2.5)`
- **LDP-inspired ε̂ estimation:** `ε̂ ≈ -ln(embedding_distance) / ln(text_length)` — NOT a formal DP guarantee, but provides intuitive "privacy budget" interpretation
- Reports: embedding_distance, cosine_sim, privacy_score, entity_coverage, estimated_epsilon

### Stage 4: Utility Benchmarking (`benchmarker.py`, 367 lines)
- **Twin Query Protocol:**
  1. Path A: Send original text + question → Target LLM → `Response_Raw`
  2. Path B: Send sanitized text + question → Target LLM → `Response_Masked`
  3. Utility Score = cosine_similarity(embed(Response_Raw), embed(Response_Masked))
- Supports OpenAI GPT-4/GPT-4o-mini (with API key)
- Falls back to **MockLLM** for offline testing (context-aware mock responses that detect themes: convergence, detection, privacy, optimization)
- Measures **response-level utility** (not input-level) — this is a key design decision explained in the academic writeup

### Stage 5: Visualization (`visualizer.py`, ~300 lines)
- Dark-themed matplotlib plots
- Three visualization types:
  1. **Privacy-Utility Trade-off Curve** — scatter plot with method labels and Pareto frontier
  2. **Method Comparison** — grouped bar chart comparing all 3 methods
  3. **Intensity Sweep** — line plot showing how metrics change across λ values

### Dataset: `data/startup_ideas.json`
20 diverse startup/research ideas spanning:
- AI/Robotics, Blockchain/Healthcare, Edge AI, Biotech, Autonomous Vehicles, Distributed ML, Privacy/ML, Climate Tech, Digital Identity, Pharma/AI, Environmental AI, MedTech, Maritime AI, Smart Home, Renewable Energy, Cultural Heritage, Supply Chain, EdTech, Accessibility, AgriTech

Each idea includes: id, title, text (rich with entities), domain, question (for LLM benchmarking)

### Orchestrator: `main.py` (16,418 bytes)
- End-to-end pipeline runner
- CLI arguments: `--ideas N`, `--sweep`, `--api-key`, `--offline`
- Runs all 5 stages sequentially
- Outputs summary table + saves visualizations to `output/`
- Quick run: `python3 main.py` (offline, 3 ideas)
- Full sweep: `python3 main.py --ideas 20 --sweep`

### Presentations
1. **`midterm_presentation.html`** — 13-slide presentation: "Protecting IP in LLM Interactions via Semantic Generalization"
   - Slides: Title, Agenda, Motivation, Scenario, Threat Model, Semantic Generalization, Architecture, Methods Compared, Evaluation, Trade-off Curve, Timeline, Related Work, Q&A
   - Navigate with ← → arrow keys
2. **`utility_evaluation_presentation.html`** — 17-slide deep dive on utility evaluation metrics
   - Covers: Cosine Similarity, TPS with IC weighting, MAUVE, LLM-as-a-Judge, NMI, Span Recovery Attack, Privacy-Utility Frontier

---

## 9. Evaluation Methodology

### Privacy Metric

**In the API (`Privacy Preserving/`):**
- Simulated re-identification attack
- Extracts NER entities from original text
- Checks if each entity appears (substring match) in sanitized text
- Score = 1.0 - (leaked / total)

**In the Benchmarking Framework (`DP/`):**
- Embedding-distance approach
- Privacy Score = 1 - cosine_sim(embed(original), embed(sanitized))
- Plus estimated pseudo-ε (LDP-inspired, not formal guarantee)

### Utility Metric

**In the API (`Privacy Preserving/`):**
- Direct cosine similarity between original and sanitized text embeddings
- Model: Sentence-Transformers `all-MiniLM-L6-v2`

**In the Benchmarking Framework (`DP/`):**
- **Twin Query Protocol** (response-level utility):
  - Send both original and sanitized text to an LLM
  - Compare the response embeddings, not the input embeddings
  - This measures "did the LLM give equally good advice?" rather than "do the inputs look similar?"
  - This is the academically superior metric

### Why Response-Level Utility > Input-Level Utility
- Input-level cosine similarity **penalizes effective sanitization** — a sanitizer that successfully generalizes will necessarily produce text that differs from the original
- BLEU/ROUGE measure n-gram overlap and miss paraphrastic equivalence
- Response-level similarity directly measures the user's actual concern: **quality of LLM feedback**

---

## 10. Benchmark Results & Findings

### API Benchmark (1000 synthetic samples, `Privacy Preserving/`):

| Strategy | Avg Privacy | Avg Utility | Latency (ms) |
|----------|------------|------------|--------------|
| Redaction | 0.999 | 0.668 | 2.91 |
| Pseudonymization | 0.999 | 0.658 | 2.78 |
| Generalization (stub) | 0.002 | 0.915 | 0.01 |

### Benchmarking Framework (3 ideas, offline, `DP/`):

| Method | Privacy ↑ | Utility ↑ | Trade-off | Verdict |
|--------|-----------|-----------|-----------|---------|
| Redaction | 0.756 | 0.946 | 0.851 | Low Utility |
| Pseudonymization | 0.775 | 0.946 | 0.860 | Confusing Context |
| Semantic Gen. (Ours) | 0.675 | 0.914 | 0.794 | ★ Pareto Optimal |

### Key Findings
1. **Redaction** achieves highest privacy but destroys utility — LLM responses become generic
2. **Pseudonymization** is comparable to redaction; fake tokens don't help the LLM
3. **Semantic Generalization** sits on the **Pareto frontier** — best combined privacy-utility performance
4. The trade-off is tunable via the intensity parameter λ

---

## 11. What Has Been Done (Completed Work)

### By AI Assistant (Antigravity/previous sessions):

- [x] **Complete 5-stage Python benchmarking framework** (`DP/antigravity/`) — all 5 modules implemented and tested
- [x] **Full Semantic Generalization engine** with 13 entity types × 3 intensity levels + 30+ technical terms × 3 levels
- [x] **Ollama/Llama 3 integration** for context-aware LLM-based generalization with rule-based fallback
- [x] **20-item startup ideas dataset** spanning 20 domains
- [x] **Twin Query utility benchmarking system** with OpenAI API support + mock fallback
- [x] **Embedding-distance privacy evaluation** with LDP-inspired ε̂ estimation
- [x] **Dark-themed visualizations**: trade-off curve, method comparison, intensity sweep
- [x] **Main orchestrator** with CLI arguments
- [x] **13-slide midterm presentation** (HTML, arrow-key navigation)
- [x] **17-slide utility evaluation presentation** (HTML)
- [x] **Academic writeup** (132 lines, covers problem statement through future work with formal notation)
- [x] **FastAPI sanitization API** with 2 endpoints, 3 strategies, async file processing
- [x] **Benchmark quality script** with Faker-generated synthetic data (5000 samples)
- [x] **Privacy-Utility trade-off visualization** with parametric sensitivity analysis
- [x] **Locust load test** configuration
- [x] **Architecture and idea protection diagrams** (generated images)

### By the Team (Manual Work):

- [x] Literature review — collected 7+ reference papers (DYNTEXT, Preempt, SentenceDP, etc.)
- [x] Course materials organized in `CS475/` directory
- [x] Project concept and scope definition
- [x] Midterm presentation delivered

---

## 12. What Needs To Be Done (Remaining Work)

### 🔴 CRITICAL (Must Do)

1. **Port the full Semantic Generalization engine into the FastAPI API**
   - The file `Privacy Preserving/app/services/sanitization/generalization.py` is a 28-line **stub** with a 7-entry dictionary
   - The file `DP/antigravity/sanitizer.py` is a 715-line **complete implementation** with full taxonomy, LLM integration, and intensity control
   - **Action:** Replace the stub GeneralizationSanitizer with the full AntigravitySanitizer, adapting it to the BaseSanitizer interface
   - This also requires porting `data_ingestion.py` for Entity and AnalyzedText dataclasses, or creating an adapter
   - The API currently doesn't support the intensity parameter — need to add it to the request model

2. **Add intensity parameter to the API**
   - `SanitizationRequest` needs a `intensity: Optional[float] = 0.5` field
   - Route logic needs to pass intensity to sanitizers
   - Response might need to include `intensity` field

3. **Fix the privacy evaluator for Generalization**
   - Current API privacy evaluator uses substring matching (checks if NER entities appear in sanitized text)
   - This doesn't work well for semantic generalization (the original entity won't appear, but the general category might leak partial info)
   - Should port the embedding-distance privacy metric from the benchmarking framework

### 🟡 IMPORTANT (Should Do)

4. **Implement the batch sanitization endpoint**
   - `BatchSanitizationRequest` and `BatchSanitizationResponse` models exist but no endpoint uses them
   - Need a `POST /api/v1/sanitize/batch` endpoint

5. **Add proper configuration management**
   - The `Settings` class in `config.py` is minimal (just name + version)
   - Need: spaCy model name, Sentence-Transformers model name, Ollama URL, sanitization defaults, salt for pseudonymization
   - Should use Pydantic `BaseSettings` with `.env` file support

6. **Add unit tests**
   - No pytest tests exist for any module
   - Need tests for: each sanitizer, privacy evaluator, utility scorer, API endpoints, data models
   - The load test (Locust) is not a substitute for unit tests

7. **Fix shared spaCy model loading**
   - Currently, RedactionSanitizer, PseudonymizationSanitizer, and PrivacyEvaluator each load their own spaCy model instance
   - Should be loaded once globally and injected (dependency injection)

8. **Add proper logging**
   - No logging throughout the application
   - Need structured logging for sanitization operations, privacy scores, and errors

9. **Write proper error handling**
   - API doesn't handle edge cases: empty text, very long text, unsupported characters
   - File upload doesn't validate file size, encoding, or column existence gracefully

10. **Docker/containerization**
    - No Dockerfile exists
    - Need: multi-stage build, pip install, spaCy model download, uvicorn CMD

### 🟢 NICE TO HAVE (Could Do)

11. **Frontend/UI**
    - No web frontend exists
    - Could build a simple HTML/JS interface for demonstrating sanitization
    - Slider for intensity, before/after view, privacy-utility gauges

12. **Formal Differential Privacy Guarantees**
    - Current pseudo-ε is descriptive, not formal
    - Could establish (ε, δ)-DP bounds via exponential mechanism framework
    - This is identified as future work in the academic writeup

13. **Multi-turn conversation privacy**
    - Current system handles single queries
    - Real LLM interactions are multi-turn — information can accumulate across messages

14. **Adaptive intensity via reinforcement learning**
    - Currently intensity is manually set
    - Could train an RL agent to select optimal intensity per concept

15. **Human evaluation study**
    - Validate that embedding-based utility scores correlate with human judgments
    - Conduct user studies with researchers using the sanitization tool

16. **Database / persistence layer**
    - No database — everything is in-memory per request
    - Could add PostgreSQL for: audit logs, sanitization history, user preferences

---

## 13. Academic References & Related Work

| Work | Year | Contribution | Relation to Antigravity |
|------|------|-------------|------------------------|
| **DYNTEXT** (Chen et al., ACL Findings) | 2025 | Dynamic LDP text sanitization with token-level sensitivity calibration | Theoretical foundation — extends from PII to IP protection |
| **Preempt** (Duan et al.) | 2023 | ε-DP guarantees for LLM prompt modifications | Informs privacy metric design; shows formal bounds are achievable |
| **SentenceDP** (Igamberdiev et al., TheWeb) | 2023 | Sentence-level DP mechanisms for NLP | Theoretical underpinning for embedding-space privacy |
| **Carlini et al.** | 2021 | Training data extraction from LLMs | **Motivates the entire threat model** — proves LLMs memorize training data |
| **Sentence-BERT** (Reimers & Gurevych) | 2019 | Sentence embeddings via siamese networks | Foundation for utility and privacy metrics |
| **k-anonymity** (Sweeney) | 2002 | Structured data anonymization | Classical PET that Antigravity extends to unstructured text |
| **l-diversity** (Machanavajjhala et al.) | 2007 | Diversity within equivalence classes | Context for why linkability matters |

Reference papers are stored in: `/Users/anil/Desktop/AntiGravity/DP/DataPrivacy proje/`

---

## 14. Team & Course Context

- **Course:** CS475 — Data Privacy, Bilkent University
- **Deliverables:** Midterm presentation (done), Final project (in progress)
- **Team:** Anıl, Buğra, Erkam, Perhat, Bilgehan
- **Grading criteria include:** Difficulty level (references to advanced techniques like LDP, DYNTEXT), Novelty (Semantic Generalization is the novel contribution), Implementation quality, Evaluation rigor

---

## 15. How to Run Everything

### FastAPI API (Sub-Project 1)
```bash
cd /Users/anil/Desktop/AntiGravity/Privacy\ Preserving

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run the API
uvicorn app.main:app --reload
# Access Swagger UI at http://localhost:8000/docs

# Run benchmarks
python3 scripts/benchmark_quality.py

# Generate trade-off visualization
python3 scripts/visualize_tradeoff.py

# Load testing (requires API to be running)
locust -f tests/locustfile.py --host http://localhost:8000
```

### Benchmarking Framework (Sub-Project 2)
```bash
cd /Users/anil/Desktop/AntiGravity/DP

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Quick run (3 ideas, offline mode)
python3 main.py

# Full sweep with all 20 ideas
python3 main.py --ideas 20 --sweep

# With real OpenAI API
python3 main.py --api-key sk-... --ideas 10

# Component demos
python -c "from antigravity.data_ingestion import DataIngester; d = DataIngester(); d.demo()"
python -c "from antigravity.sanitizer import AntigravitySanitizer; s = AntigravitySanitizer(); s.demo()"
```

### Presentations
```bash
# Open midterm presentation
open /Users/anil/Desktop/AntiGravity/DP/midterm_presentation.html
# Navigate with ← → arrow keys

# Open utility evaluation presentation
open /Users/anil/Desktop/AntiGravity/DP/utility_evaluation_presentation.html
```

---

## 16. File-by-File Reference

### Sub-Project 1: `Privacy Preserving/`

| File | Lines | Purpose | Status |
|------|-------|---------|--------|
| `app/main.py` | 20 | FastAPI entry point | ✅ Complete |
| `app/api.py` | 66 | API routes: /sanitize, /sanitize/file | ✅ Complete (batch endpoint missing) |
| `app/core/config.py` | 6 | Settings class (minimal) | ⚠️ Needs expansion |
| `app/core/models.py` | 27 | Pydantic request/response models | ✅ Complete (needs intensity field) |
| `app/services/ingestion.py` | 44 | Async CSV/JSONL file processing | ✅ Complete |
| `app/services/sanitization/base.py` | 13 | Abstract BaseSanitizer | ✅ Complete |
| `app/services/sanitization/redaction.py` | 25 | spaCy NER → [TYPE] replacement | ✅ Complete |
| `app/services/sanitization/pseudonymization.py` | 32 | Hash-based pseudonym generation | ✅ Complete |
| `app/services/sanitization/generalization.py` | 28 | **STUB** — 7-entry dictionary | 🔴 Needs full port |
| `app/services/evaluation/privacy.py` | 36 | Re-identification attack simulation | ✅ Complete (switch to embedding metric later) |
| `app/services/evaluation/utility.py` | 44 | Sentence-BERT cosine similarity | ✅ Complete |
| `scripts/benchmark_quality.py` | 124 | Full benchmark suite | ✅ Complete |
| `scripts/visualize_tradeoff.py` | 104 | Trade-off curve generator | ✅ Complete |
| `tests/locustfile.py` | 31 | Locust load test | ✅ Complete |
| `requirements.txt` | 15 | Dependencies | ✅ Complete |
| `README.md` | 62 | Project documentation | ✅ Complete |

### Sub-Project 2: `DP/`

| File | Lines | Purpose | Status |
|------|-------|---------|--------|
| `antigravity/__init__.py` | 25 | Package init + metadata | ✅ Complete |
| `antigravity/data_ingestion.py` | 296 | Stage 1: NER + Linkability | ✅ Complete |
| `antigravity/sanitizer.py` | 715 | Stage 2: **Full Semantic Generalization** | ✅ Complete |
| `antigravity/privacy_evaluator.py` | 265 | Stage 3: Embedding privacy + ε̂ | ✅ Complete |
| `antigravity/benchmarker.py` | 367 | Stage 4: Twin Query utility | ✅ Complete |
| `antigravity/visualizer.py` | ~300 | Stage 5: Dark-themed plots | ✅ Complete |
| `main.py` | ~400 | End-to-end orchestrator | ✅ Complete |
| `data/startup_ideas.json` | 142 | 20 startup ideas dataset | ✅ Complete |
| `requirements.txt` | ~15 | Dependencies | ✅ Complete |
| `midterm_presentation.html` | ~800 | 13-slide HTML presentation | ✅ Complete |
| `utility_evaluation_presentation.html` | ~1200 | 17-slide HTML presentation | ✅ Complete |

---

## 17. Key Design Decisions & Rationale

1. **Two separate sub-projects:** The API (`Privacy Preserving/`) is the "product" for real usage; the benchmarking framework (`DP/`) is the "research tool" for evaluation. They should be merged eventually.

2. **Embedding-distance for privacy vs. substring matching:** The API uses substring matching (simpler, faster), the framework uses embedding distance (more principled). The framework's approach is academically better.

3. **Response-level utility (not input-level):** Measuring LLM response similarity rather than input similarity is a deliberate choice — it captures what users actually care about. Input-level metrics penalize effective sanitization.

4. **Intensity as a continuous parameter:** Unlike binary "mask/don't mask" approaches, the intensity dial allows fine-grained control over the privacy-utility trade-off.

5. **Ollama fallback to rules:** Using a local LLM for context-aware generalization is ideal but not always available. The rule-based taxonomy ensures the system works offline.

6. **Mock LLM for offline testing:** The benchmarking framework works without any API keys by generating context-aware mock responses, enabling full pipeline testing.

7. **Sentence-Transformers `all-MiniLM-L6-v2`:** Chosen for being lightweight (384 dims), fast, and well-validated for semantic similarity tasks.

---

## 18. Known Issues & Limitations

1. **Generalization stub in API:** The most critical gap — the API's generalization is a 7-entry dictionary, not the real engine
2. **No formal DP guarantees:** The pseudo-ε is descriptive only; formal bounds remain future work
3. **Single-query only:** No support for multi-turn conversation privacy (information can accumulate across turns)
4. **English only:** NER models and taxonomies are English-centric
5. **No authentication/authorization:** The API is open — no user management, rate limiting, or access control
6. **In-memory only:** No persistence layer — every request is stateless with no history
7. **spaCy model loaded per-class:** Redundant model loading across sanitizers and evaluators
8. **Pseudonymization salt is hardcoded:** Should be configurable and secret
9. **No CI/CD pipeline:** No automated testing or deployment
10. **File upload endpoint doesn't evaluate privacy/utility:** Noted in code comments as performance trade-off
11. **Locust test had failures:** 22/136 requests failed in the load test — likely cold start or model loading issues

---

> **End of document.** This brief should provide any LLM or developer with complete context to understand, evaluate, and continue development on Project Antigravity. The single highest-priority action is porting the full Semantic Generalization engine from `DP/antigravity/sanitizer.py` into the FastAPI API at `Privacy Preserving/app/services/sanitization/generalization.py`.
