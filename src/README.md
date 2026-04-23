# Local LLM Sanitizer (Flask backend)

Owned by Bilgehan + Erkam.

## Endpoints

- `POST /sanitize` — body `{idea, ollama_url?, model?, temperature?, system_prompt?}`,
  streams NDJSON: `{"chunk": "..."}` lines while the model generates,
  followed by a final `{"done": true}`.
- `GET /models?ollama_url=...` — returns the list of locally available
  Ollama models.

## Run

```bash
# Prereqs: Ollama installed and serving
ollama serve &
ollama pull gemma3:4b      # or any other instruction-tuned model

# Activate the project venv first (see top-level README.md)
python src/sanitizer.py    # listens on http://127.0.0.1:5174
```

## Web UI

`src/sanitizer_tester.html` is a single-file front-end you can open
directly in a browser (or via VS Code Live Server) to test the
sanitizer interactively.

You may need to set `OLLAMA_ORIGINS=*` so the browser can reach
Ollama from `file://`. See `src/README_RUN.txt` for the original run
notes (Windows-flavoured but portable).
