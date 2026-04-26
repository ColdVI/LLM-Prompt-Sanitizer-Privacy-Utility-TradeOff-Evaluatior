"""LLM-as-judge similarity scorer.

Given two answers (one to a raw prompt, one to a sanitized prompt) the judge
LLM is asked to rate semantic similarity on a 0.00-1.00 scale. The judge
sees only the answers, not the prompts and not which answer was the
sanitized one, so it cannot be biased by knowing the rewrite happened.
"""

from __future__ import annotations

import re
from typing import Protocol


JUDGE_PROMPT = """You are an impartial evaluator comparing two answers to the same kind of question.

ANSWER A:
{answer_a}

ANSWER B:
{answer_b}

Rate how semantically similar these two answers are on a continuous scale from 0.00 to 1.00:
- 1.00 = essentially the same meaning, same recommendation, same key points
- 0.75 = clearly aligned, mostly the same conclusions, minor differences in detail
- 0.50 = partially aligned, related but with substantial differences in framing or content
- 0.25 = weak alignment, only superficially related
- 0.00 = unrelated or contradicting

Respond with ONLY a single decimal number between 0.00 and 1.00. No explanation, no other text."""


class _LLMLike(Protocol):
    def query(self, prompt: str) -> str: ...


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_score(raw: str) -> float:
    """Pull the first number out of the judge's response and clamp to [0,1]."""
    if not raw:
        return 0.0
    match = _NUMBER_RE.search(raw)
    if not match:
        return 0.0
    try:
        value = float(match.group())
    except ValueError:
        return 0.0
    if value > 1.0 and value <= 100.0:
        # Some judges respond on a 0-100 scale even when asked for 0-1.
        value = value / 100.0
    return max(0.0, min(1.0, value))


def judge_pair(judge: _LLMLike, answer_a: str, answer_b: str) -> tuple[float, str]:
    """Return (similarity_in_[0,1], raw_judge_response)."""
    if not (answer_a or "").strip() and not (answer_b or "").strip():
        return 1.0, "[both blank, by convention 1.0]"
    if not (answer_a or "").strip() or not (answer_b or "").strip():
        return 0.0, "[one blank, by convention 0.0]"
    raw = judge.query(JUDGE_PROMPT.format(answer_a=answer_a, answer_b=answer_b))
    return parse_score(raw), raw
