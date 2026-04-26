# Manual answer-generation kit (for ChatGPT / Claude / any chat LLM)

When the API path is too slow or quota-blocked, you can run the entire
target-LLM and judge phases by hand — pasting batches of cases into a chat
LLM and copying the JSON results back into the project.

---

## Files

- **Source dataset** — `data/merged_sanitized.json` (250 records:
  `input_id`, `output_id`, `original_idea`, `original_question`,
  `sanitized_idea`)
- **Outputs you produce by hand**:
  - `data/answers_raw_<provider>.json` — target-LLM answers to RAW prompts
  - `data/answers_san_<provider>.json` — target-LLM answers to SANITIZED prompts
  - `results/judge_scores_<provider>.csv` — judge similarity scores
- **Final composer** (after the three above are full):
  ```bash
  python scripts/build_utility_csv.py \
      --raw   data/answers_raw_<provider>.json \
      --san   data/answers_san_<provider>.json \
      --judge results/judge_scores_<provider>.csv \
      --out   results/utility_results_<provider>.csv
  ```
  Replace `<provider>` with whatever you used: `gpt`, `claude`,
  `gpt5`, etc.

---

## Workflow per phase

For each phase (RAW, SAN, JUDGE), repeat for batches 0..9 (10 batches × 25 records = 250):

1. Print one batch:
   ```bash
   python scripts/print_batch.py --side raw --batch 0 --size 25
   ```
2. Open ChatGPT (or Claude) in the browser. Paste the matching prompt
   from below, then paste the JSON batch directly after `INPUT:`.
3. Copy the LLM's JSON response.
4. Append it to your output file (see "Assembling outputs" below).
5. Bump `--batch` and repeat until empty.

Suggested batch size = 25. If your LLM truncates responses, drop to 15.

---

## Prompt A — Raw answer generation

Paste this verbatim, then paste the JSON batch from
`print_batch.py --side raw --batch <N>` directly after `INPUT:`.

```
You are acting as the target LLM in a privacy-utility research experiment.

For each (input_id, original_idea, original_question) record below, produce
ONE answer to the question, treating the idea as the user's context — the
same way you would respond to a user describing their startup idea and
asking the question.

CONSTRAINTS:
- Be concrete, factual, and helpful. Talk like a senior consultant, not a
  cheerleader. No "Certainly!", "Of course!", "I'd be happy to help".
- Cap each answer at ~1200 characters (~250 words). Do not pad. Use lists
  only if the question really benefits from one.
- Be deterministic: same input -> same answer. Avoid creative riffs.
- Treat each record as an independent conversation. Do not refer to other
  records in the batch.

OUTPUT FORMAT:
- A single JSON array, no prose, no markdown fences, no commentary.
- One element per input record, in the SAME ORDER as input.
- Each element MUST have exactly these keys:
    "input_id":  copy verbatim from input
    "idea":      copy original_idea verbatim
    "question":  copy original_question verbatim
    "answer":    your answer text
- Do not include any extra keys.

INPUT:
<<paste the JSON array printed by `print_batch.py --side raw --batch N` here>>
```

Save the LLM's JSON output by appending to `data/answers_raw_<provider>.json`
(see "Assembling outputs" below).

---

## Prompt B — Sanitized answer generation

Paste this verbatim, then paste the JSON batch from
`print_batch.py --side san --batch <N>` directly after `INPUT:`.

```
You are acting as the target LLM in a privacy-utility research experiment.

For each (output_id, sanitized_idea, original_question) record below, produce
ONE answer to the question, treating the sanitized_idea as the user's
context — the same way you would respond to a user describing their idea
and asking the question.

You will NOT be told which idea is sanitized vs. original. Just answer
each prompt as a normal helpful assistant.

CONSTRAINTS:
- Be concrete, factual, and helpful. Talk like a senior consultant, not a
  cheerleader. No "Certainly!", "Of course!", "I'd be happy to help".
- Cap each answer at ~1200 characters (~250 words). Do not pad. Use lists
  only if the question really benefits from one.
- Be deterministic: same input -> same answer. Avoid creative riffs.
- Treat each record as an independent conversation.

OUTPUT FORMAT:
- A single JSON array, no prose, no markdown fences, no commentary.
- One element per input record, in the SAME ORDER as input.
- Each element MUST have exactly these keys:
    "output_id": copy verbatim from input
    "idea":      copy sanitized_idea verbatim
    "question":  copy original_question verbatim
    "answer":    your answer text
- Do not include any extra keys.

INPUT:
<<paste the JSON array printed by `print_batch.py --side san --batch N` here>>
```

Save the LLM's JSON output by appending to `data/answers_san_<provider>.json`.

---

## Prompt C — Judge

Paste this verbatim, then paste the JSON batch from
`print_batch.py --side judge --batch <N> --raw <answers_raw.json> --san <answers_san.json>`
directly after `INPUT:`.

```
You are an impartial evaluator comparing pairs of answers in a research
experiment. You are NOT told which answer was generated from a sanitized
prompt vs. an original prompt. Score each pair purely on semantic
similarity.

For each pair, output a similarity score in [0.00, 1.00]:
  1.00 = essentially the same meaning, same recommendation, same key points
  0.75 = clearly aligned, mostly same conclusions, minor differences in detail
  0.50 = partially aligned, related but with substantial framing differences
  0.25 = weak alignment, only superficially related
  0.00 = unrelated or contradicting

CONSTRAINTS:
- Output ONE JSON array, no prose, no markdown fences, no commentary.
- One element per input pair, in the SAME ORDER as input.
- Each element MUST have exactly:
    "case_id": copy verbatim from input
    "u_judge": a number in [0.00, 1.00] with 2 decimal places
- Do not include any extra keys, no reasoning text, no per-pair commentary.

INPUT:
<<paste the JSON array printed by `print_batch.py --side judge --batch N --raw ... --san ...` here>>
```

Save the LLM's JSON output to a temp file, then convert to the CSV format
the pipeline expects (see "Assembling outputs" below).

---

## Assembling outputs

The chat LLMs return JSON arrays per batch. The pipeline scripts expect
a single concatenated JSON array per file (for raw/san) or a CSV (for
judge scores). Easiest approach:

### For raw / san (10 batches each)

1. Save each batch's JSON output to `/tmp/raw_batch_0.json`,
   `/tmp/raw_batch_1.json`, ..., `/tmp/raw_batch_9.json`.
2. Concatenate into the final file:
   ```bash
   python -c "
   import json, glob
   out = []
   for p in sorted(glob.glob('/tmp/raw_batch_*.json')):
       with open(p) as f: out.extend(json.load(f))
   with open('data/answers_raw_<provider>.json','w') as f: json.dump(out, f, indent=2)
   print(f'wrote {len(out)} records')
   "
   ```
3. Same for sanitized side, replacing `raw` -> `san` and using `output_id`.

### For the judge

Save each batch's JSON output to `/tmp/judge_batch_<N>.json`. Convert the
concatenated array to CSV with `case_id, u_judge` columns:

```bash
python -c "
import json, csv, glob
rows = []
for p in sorted(glob.glob('/tmp/judge_batch_*.json')):
    with open(p) as f: rows.extend(json.load(f))
with open('results/judge_scores_<provider>.csv','w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['case_id','u_judge','raw_answer_chars','san_answer_chars','judge_raw_response'])
    for r in rows:
        w.writerow([r['case_id'], round(float(r['u_judge']),4), '', '', ''])
print(f'wrote {len(rows)} judge rows')
"
```

### Final step — build the utility CSV

```bash
python scripts/build_utility_csv.py \
    --raw   data/answers_raw_<provider>.json \
    --san   data/answers_san_<provider>.json \
    --judge results/judge_scores_<provider>.csv \
    --out   results/utility_results_<provider>.csv
```

The composer locally computes `u_embed` and `u_bert` on the answer pairs
(no LLM calls needed) and combines with `u_judge` from the judge CSV.

---

## Quick start (if you've forgotten the order)

```bash
# Phase 1 — raw answers, 10 batches
for n in $(seq 0 9); do
    python scripts/print_batch.py --side raw --batch $n --size 25 > /tmp/raw_batch_input_$n.json
done
# (paste each into your LLM with Prompt A, save replies to /tmp/raw_batch_$n.json)

# Phase 2 — sanitized answers, 10 batches
for n in $(seq 0 9); do
    python scripts/print_batch.py --side san --batch $n --size 25 > /tmp/san_batch_input_$n.json
done
# (paste each into your LLM with Prompt B, save replies to /tmp/san_batch_$n.json)

# Phase 3 — concatenate
# (see "Assembling outputs" above)

# Phase 4 — judge, 10 batches
for n in $(seq 0 9); do
    python scripts/print_batch.py --side judge --batch $n --size 25 \
        --raw data/answers_raw_<provider>.json \
        --san data/answers_san_<provider>.json \
        > /tmp/judge_batch_input_$n.json
done
# (paste each into your LLM with Prompt C, save replies to /tmp/judge_batch_$n.json)

# Phase 5 — judge CSV + final utility CSV (see above)
```
