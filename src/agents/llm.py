"""Groq LLM narrative generation with a hard guard against invented numbers."""
from __future__ import annotations

import logging
import re

from src.config import env

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "llama-3.3-70b-versatile"
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
ALWAYS_ALLOWED = {24.0}  # "next 24 hours"

SYSTEM_PROMPT = (
    "You write short, plain-language weather and air-quality summaries for Lahore, Pakistan. "
    "Use ONLY the facts provided. Copy every number exactly as given; never compute, estimate, "
    "round differently, or add numbers that are not in the facts. State which source the forecast "
    "comes from. If AQI is unavailable or only a model estimate, say so. Mention alerts and any "
    "reliability caveat given. Maximum 140 words, no bullet lists, no markdown headings."
)


class LLMError(RuntimeError):
    """LLM unavailable, failed, or produced an unacceptable answer."""


def llm_configured() -> bool:
    return bool(env("GROQ_API_KEY"))


def numbers_in(text: str) -> list[float]:
    return [float(m) for m in NUMBER_RE.findall(text)]


def unsupported_numbers(narrative: str, facts_text: str) -> list[float]:
    """Numbers in ``narrative`` that do not appear (within rounding) in ``facts_text``."""
    allowed = set(numbers_in(facts_text)) | ALWAYS_ALLOWED
    bad = []
    for x in numbers_in(narrative):
        tol = 0.5 if abs(x) >= 1 or float(x).is_integer() else 0.05
        if not any(abs(x - a) <= tol for a in allowed):
            bad.append(x)
    return bad


def generate_narrative(facts_text: str, client=None, model: str | None = None, timeout: float = 25.0) -> str:
    """Return a validated narrative or raise ``LLMError``."""
    if client is None:
        key = env("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY not set")
        try:
            from groq import Groq
            client = Groq(api_key=key, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Could not create Groq client: {exc}") from exc
    try:
        resp = client.chat.completions.create(
            model=model or env("GROQ_MODEL", DEFAULT_MODEL), temperature=0.2, max_tokens=400,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": f"FACTS:\n{facts_text}\n\nWrite the summary."}])
        text = (resp.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001 - any API/network failure must degrade gracefully
        raise LLMError(f"Groq request failed: {exc}") from exc
    if not text:
        raise LLMError("LLM returned an empty response")
    bad = unsupported_numbers(text, facts_text)
    if bad:
        raise LLMError(f"LLM output rejected: numbers not present in supplied facts: {bad}")
    return text
