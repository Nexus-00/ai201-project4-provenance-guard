"""Detection signals for the provenance guard.

Two independent signals, combined into a single confidence score:

  * Signal 1 (alpha) - an LLM (Groq) rates how stylistically similar the text
    is to AI-generated writing, returning a float in [0.00, 1.00]. The prompt
    targets the same tells the slop-score project weighs: overused "slop"
    words, "not-X-but-Y" contrast patterns, rhetorical questions, and the
    excessive use of em-dashes / bold / italics.
    Reference: https://github.com/sam-paech/slop-score

  * Signal 2 (beta) - a deterministic integer count of matches against a
    curated AI "slop" vocabulary (single words + multi-word phrases/trigrams)
    plus a "not-X-but-Y" regex. Word list grounded in published compilations
    (Grammarly, contentbeta) of words/phrases LLMs overuse.

Combination (per planning.md):

    confidence = clamp(alpha + (e ** beta) / word_count, 0.00, 1.00)

The exponential term makes beta dominate quickly, so confidence is
intentionally easier to push toward 1.00 (AI) than toward 0.00 (human).
"""

import json
import math
import os
import re
from typing import cast

from groq import Groq, RateLimitError

# Signal 1 model fallback chain. Rate limits are tracked per-model on Groq,
# so when one model returns 429 we fall through to the next. Order is most- to
# least-preferred. Override with the GROQ_MODELS env var (comma-separated).
_DEFAULT_GROQ_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",  # most capable; Groq's recommended llama replacement
    "openai/gpt-oss-20b",
    "qwen/qwen3.6-27b",
    "llama-3.3-70b-versatile",  # deprecated 2026-06-17; last-resort fallback
)
GROQ_MODELS: tuple[str, ...] = (
    tuple(m.strip() for m in os.environ.get("GROQ_MODELS", "").split(",") if m.strip())
    or _DEFAULT_GROQ_MODELS
)

# Saturation constant for the bounded beta term beta / (beta + BETA_K).
# Larger k => beta must be higher to push the term toward 1.0.
BETA_K: float = 6.0

# --- Signal 2 vocabulary -------------------------------------------------
# Single words LLMs overuse relative to human baselines (lowercased).
SLOP_WORDS: frozenset[str] = frozenset(
    {
        "delve", "delved", "delving", "moreover", "furthermore", "however",
        "indeed", "subsequently", "accordingly", "crucial", "vital", "pivotal",
        "essential", "comprehensive", "robust", "seamless", "innovative",
        "leverage", "optimize", "optimise", "endeavor", "endeavour", "foster",
        "cultivate", "harness", "bolster", "underscore", "elevate", "embark",
        "unlock", "navigate", "navigating", "realm", "landscape", "tapestry",
        "intricate", "multifaceted", "nuanced", "holistic", "paradigm",
        "synergy", "streamline", "testament", "beacon", "meticulous",
        "bustling", "whimsical", "ever-evolving", "game-changer",
    }
)

# Multi-word phrases / bigrams / trigrams characteristic of AI writing.
SLOP_PHRASES: tuple[str, ...] = (
    "in today's fast-paced world",
    "it's important to note",
    "it's worth noting",
    "when it comes to",
    "at the end of the day",
    "in the realm of",
    "a testament to",
    "plays a crucial role",
    "navigate the complexities",
    "rich tapestry",
    "treasure trove",
    "needle in a haystack",
    "in conclusion",
    "dive into",
    "let's dive in",
)

# "not just X, but Y" style contrast constructions (slop-score: 25% weight).
NOT_X_BUT_Y: re.Pattern[str] = re.compile(
    r"\bnot\s+(?:just|only|merely|simply)?\s*[\w']+,?\s+but\b"
)

_WORD_RE: re.Pattern[str] = re.compile(r"[a-zA-Z']+")
_SCORE_RE: re.Pattern[str] = re.compile(r"\d*\.?\d+")

# Stylistic dimensions the LLM rates for Signal 1. Kept distinct from Signal 2
# (which counts slop words / not-X-but-Y lexically) to avoid double-weighting.
# alpha is the average of these sub-scores, which yields finer granularity
# than asking the model for a single number (LLMs anchor on round values).
RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "generic_ai_phrasing",
    "rhetorical_questions",
    "formatting_overuse",
    "symmetric_structure",
    "vague_authority_tone",
)

# alpha aggregates the sub-scores with a power mean: (mean(x ** p)) ** (1 / p).
# p=1 is the arithmetic mean (dilutes strong tells, since AI prose scores 0 on
# several dimensions); higher p biases toward the strongest tells while staying
# continuous (unlike max, which collapses to a single round sub-score).
ALPHA_AGG_POWER: float = 3.0

_ALPHA_INSTRUCTION: str = (
    "You are an AI-text detector. Rate the user's text on each stylistic tell "
    "of AI-generated writing, from 0.0 (absent / clearly human) to 1.0 "
    "(strongly present / clearly AI):\n"
    "- generic_ai_phrasing: templated, generic phrasing and transitions\n"
    "- rhetorical_questions: use of rhetorical questions\n"
    "- formatting_overuse: excessive em-dashes, bold, or italics\n"
    "- symmetric_structure: unnaturally balanced/symmetric structure and "
    "uniform sentence rhythm\n"
    "- vague_authority_tone: hedging, vague appeals to authority (e.g. "
    "'studies show'), and a lack of specific lived detail\n"
    "Respond with ONLY a JSON object with exactly these five keys and numeric "
    'values, e.g. {"generic_ai_phrasing": 0.4, "rhetorical_questions": 0.0, '
    '"formatting_overuse": 0.3, "symmetric_structure": 0.6, '
    '"vague_authority_tone": 0.5}'
)


def count_words(text: str) -> int:
    """Return the number of word tokens in the text."""
    return len(_WORD_RE.findall(text))


def compute_signal_alpha(text: str, client: Groq | None = None) -> float:
    """Signal 1: LLM-rated AI-similarity in [0.00, 1.00].

    Requires GROQ_API_KEY in the environment. Pass a Groq client to reuse a
    connection / inject a stub in tests. Tries each model in GROQ_MODELS in
    order, falling through to the next on a per-model rate limit (429).
    """
    groq_client: Groq = client if client is not None else Groq()
    last_error: RateLimitError | None = None
    for model in GROQ_MODELS:
        try:
            completion = groq_client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _ALPHA_INSTRUCTION},
                    {"role": "user", "content": text},
                ],
            )
            content: str | None = completion.choices[0].message.content
            return _parse_rubric(content)
        except RateLimitError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    return 0.0


def _parse_alpha(content: str | None) -> float:
    """Extract the first number from the LLM reply, clamped to [0.00, 1.00]."""
    if not content:
        return 0.0
    match = _SCORE_RE.search(content)
    if match is None:
        return 0.0
    return max(0.0, min(1.0, float(match.group())))


def _parse_rubric(content: str | None) -> float:
    """Average the rubric sub-scores from the LLM's JSON reply -> [0.00, 1.00].

    Falls back to single-number parsing if the reply is not valid rubric JSON.
    """
    if not content:
        return 0.0
    start: int = content.find("{")
    end: int = content.rfind("}")
    if start == -1 or end <= start:
        return _parse_alpha(content)
    try:
        parsed: object = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return _parse_alpha(content)
    if not isinstance(parsed, dict):
        return _parse_alpha(content)
    rubric: dict[str, object] = cast(dict[str, object], parsed)

    scores: list[float] = []
    for key in RUBRIC_DIMENSIONS:
        value: object = rubric.get(key)
        # Reject bools (a subclass of int) and non-numerics.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        scores.append(max(0.0, min(1.0, float(value))))
    if not scores:
        return _parse_alpha(content)
    mean_of_powers: float = sum(math.pow(s, ALPHA_AGG_POWER) for s in scores) / len(scores)
    power_mean: float = math.pow(mean_of_powers, 1.0 / ALPHA_AGG_POWER)
    return max(0.0, min(1.0, power_mean))


def compute_signal_beta(text: str) -> int:
    """Signal 2: count of AI-slop word / phrase / pattern matches in the text."""
    lowered: str = text.lower()
    tokens: list[str] = _WORD_RE.findall(lowered)

    word_hits: int = sum(1 for token in tokens if token in SLOP_WORDS)
    phrase_hits: int = sum(
        len(re.findall(r"\b" + re.escape(phrase) + r"\b", lowered))
        for phrase in SLOP_PHRASES
    )
    pattern_hits: int = len(NOT_X_BUT_Y.findall(lowered))

    return word_hits + phrase_hits + pattern_hits


def compute_confidence(alpha: float, beta: int, word_count: int) -> float:
    """Combine both signals into a confidence score in [0.00, 1.00].

    confidence = clamp(alpha + ramp * beta / (beta + BETA_K), 0.00, 1.00)

    The beta term uses bounded (saturating) growth rather than planning.md's
    e ** beta, so confidence rises smoothly with slop density instead of
    snapping to 1.00 after a handful of matches.

    Short texts carry too little evidence to flag confidently, so the beta
    term is scaled by a linear ramp that is forgiving below 12 words and
    reaches full weight at 12+ words.
    """
    ramp: float = min(1.0, word_count / 12.0)
    beta_term: float = (beta / (beta + BETA_K)) * ramp
    return max(0.0, min(1.0, alpha + beta_term))


def classify_label(confidence: float) -> str:
    """Map a confidence score to a short label (per planning.md).

    0.00-0.30 -> "Original", 0.31-0.80 -> "Mixed", 0.81-1.00 -> "AI-generated".
    """
    if confidence <= 0.30:
        return "Original"
    if confidence <= 0.80:
        return "Mixed"
    return "AI-generated"


def transparency_label(label: str, confidence: float) -> str:
    """Plain-language transparency text shown to a (non-technical) reader.

    The raw confidence is an AI-likelihood, so it is surfaced as a percentage
    and paired with prose that explains what the label means in everyday terms.
    """
    pct: int = round(confidence * 100)
    if label == "Original":
        return (
            f"Original - our analysis found no strong signs of AI generation "
            f"(about {pct}% AI-likelihood). This reads as human-written."
        )
    if label == "Mixed":
        return (
            f"Mixed - our analysis was inconclusive (about {pct}% "
            f"AI-likelihood). This shows some hallmarks of AI writing, but not "
            f"enough to judge its origin with confidence."
        )
    return (
        f"AI-generated - our analysis found strong signs of AI generation "
        f"(about {pct}% AI-likelihood)."
    )


def analyze(text: str, client: Groq | None = None) -> dict[str, str | float | int]:
    """Run both signals and return the combined attribution result."""
    alpha: float = compute_signal_alpha(text, client=client)
    beta: int = compute_signal_beta(text)
    word_count: int = count_words(text)
    confidence: float = compute_confidence(alpha, beta, word_count)
    label: str = classify_label(confidence)
    return {
        "alpha": alpha,
        "beta": beta,
        "word_count": word_count,
        "confidence": confidence,
        "label": label,
        "transparency_label": transparency_label(label, confidence),
    }
