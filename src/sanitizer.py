# pip install flask openai
import json
from flask import Flask, Response, request, stream_with_context
from flask_cors import CORS
from openai import OpenAI

app = Flask(__name__)
CORS(app)  # allow the HTML frontend (file://) to reach this server


# Load the default system prompt from an external file
import os
SYSTEM_PROMPT_PATH = os.path.join(os.path.dirname(__file__), 'system_prompt.txt')
try:
    with open(SYSTEM_PROMPT_PATH, 'r', encoding='utf-8') as f:
        DEFAULT_SYSTEM_PROMPT = f.read().strip()
except Exception as e:
    DEFAULT_SYSTEM_PROMPT = "[ERROR: Could not load system_prompt.txt]"


def get_ollama_client(base_url: str) -> OpenAI:
    return OpenAI(
        base_url=f"{base_url}/v1",
        api_key="ollama",  # required by the client but not validated locally
    )


def build_user_message(raw_idea: str, question: str = "") -> str:
    """Compose the user turn sent to the LLM."""
    if question:
        return (
            "Sanitize the following startup idea, given the question being asked about it.\n\n"
            f"IDEA: {raw_idea}\n\n"
            f"QUESTION: {question}"
        )
    return f"Sanitize the following startup idea:\n\n{raw_idea}"


def sanitize_prompt(raw_idea: str, base_url: str, model: str,
                    temperature: float = 0.2,
                    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                    question: str = "") -> str:
    """Non-streaming sanitization. Returns the full sanitized string."""
    client = get_ollama_client(base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_message(raw_idea, question)}
        ],
        temperature=temperature,
    )
    content = response.choices[0].message.content
    return content if content is not None else ""


# ---------------------------------------------------------------------------
# API endpoints consumed by the frontend
# ---------------------------------------------------------------------------

@app.route("/sanitize", methods=["POST"])
def sanitize():
    """
    POST /sanitize
    Body (JSON):
      {
        "idea":          "<raw startup idea>",
        "question":      "<question about the idea>",  // optional but recommended
        "ollama_url":    "http://localhost:11434",      // optional, default shown
        "model":         "llama3.1",                   // optional, default shown
        "temperature":   0.2,                          // optional, default shown
        "system_prompt": "..."                         // optional, overrides default
      }

    Response: streaming NDJSON — each line is either
      {"chunk": "<text>"}   while the model is generating, or
      {"done": true}        as the final line.
    """
    body = request.get_json(force=True, silent=True) or {}
    idea          = body.get("idea", "").strip()
    question      = body.get("question", "").strip()
    ollama_url    = body.get("ollama_url", "http://localhost:11434").rstrip("/")
    model         = body.get("model", "llama3.1")
    temperature   = float(body.get("temperature", 0.2))
    system_prompt = body.get("system_prompt", DEFAULT_SYSTEM_PROMPT)

    if not idea:
        return {"error": "Field 'idea' must not be empty."}, 400

    def generate():
        import httpx
        payload = {
            "model": model,
            "stream": True,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": build_user_message(idea, question)}
            ]
        }
        try:
            with httpx.stream("POST", f"{ollama_url}/api/chat",
                              json=payload, timeout=120) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        obj   = json.loads(raw_line)
                        chunk = obj.get("message", {}).get("content", "")
                        if chunk:
                            yield json.dumps({"chunk": chunk}) + "\n"
                    except json.JSONDecodeError:
                        pass
            yield json.dumps({"done": True}) + "\n"
        except Exception as exc:
            yield json.dumps({"error": str(exc)}) + "\n"

    return Response(stream_with_context(generate()),
                    mimetype="application/x-ndjson")


@app.route("/models", methods=["GET"])
def list_models():
    """
    GET /models?ollama_url=http://localhost:11434
    Returns the list of locally available Ollama models.
    """
    import httpx
    ollama_url = request.args.get("ollama_url", "http://localhost:11434").rstrip("/")
    try:
        resp = httpx.get(f"{ollama_url}/api/tags", timeout=5)
        resp.raise_for_status()
        data   = resp.json()
        models = [m["name"] for m in data.get("models", [])]
        return {"models": models}
    except Exception as exc:
        return {"error": str(exc)}, 502


if __name__ == "__main__":
    # Run with:  python sanitizer.py
    app.run(host="127.0.0.1", port=5174, debug=True)