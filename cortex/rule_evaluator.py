"""Alert rule evaluator — matches event descriptions against rule conditions.

Uses a two-tier strategy:
  1. Fast keyword matching for simple conditions
  2. LLM-based semantic matching for complex natural-language conditions

The LLM fallback uses the same OpenAI-compatible API configured for VLM.
"""

from __future__ import annotations

import logging
import os
import re

import httpx

logger = logging.getLogger("trio.rule_eval")


# Reuse VLM API config for text-only LLM calls — read lazily so dotenv can load first
def _vlm_api_base() -> str:
    return os.environ.get("VLM_API_BASE", "http://localhost:8899/v1")


def _vlm_api_key() -> str:
    return os.environ.get("VLM_API_KEY", "not-needed")


def _vlm_model() -> str:
    return os.environ.get("VLM_MODEL", "mlx-community/Qwen3-VL-8B-Instruct-4bit")


_COMPLEX_CONDITION_PATTERN = re.compile(
    r"\b(\d{1,2}\s*(am|pm|:\d{2})|morning|evening|night|noon|midnight"
    r"|between .+ and|more than|fewer than|less than|greater than|at least|at most"
    r"|consecutive|duration|minutes?|hours?|seconds?)\b",
    re.IGNORECASE,
)


def _extract_keywords(condition: str) -> list[str]:
    """Extract meaningful keywords from a condition string.

    e.g. "Alert if any person detected between 10pm and 6am"
    → ["person"]
    """
    # Remove common filler words
    stopwords = {
        "alert",
        "if",
        "any",
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "when",
        "between",
        "and",
        "or",
        "not",
        "no",
        "all",
        "detected",
        "seen",
        "observed",
        "found",
        "appears",
        "appears",
        "present",
        "at",
        "in",
        "on",
        "to",
        "for",
        "of",
        "with",
        "from",
        "by",
        "than",
        "more",
        "less",
        "above",
        "below",
        "after",
        "before",
    }
    words = re.findall(r"[a-z]+", condition.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]


def _has_complex_constraints(condition: str) -> bool:
    """Return True if the condition has temporal or numeric constraints
    that keyword matching alone cannot evaluate."""
    return bool(_COMPLEX_CONDITION_PATTERN.search(condition))


def _keyword_match(condition: str, description: str) -> bool | None:
    """Try fast keyword matching.

    Returns True/False if confident, None if LLM should decide.
    Defers to LLM when the condition contains temporal/numeric constraints.
    """
    keywords = _extract_keywords(condition)
    if not keywords:
        return None  # Can't determine, need LLM

    desc_lower = description.lower()

    # Complex constraints (time, counts, durations) — defer to LLM early
    # so synonym mismatches (e.g. "vehicles" vs "cars") don't cause false negatives
    is_complex = _has_complex_constraints(condition)

    # Check if NO keywords match
    any_present = any(kw in desc_lower for kw in keywords)
    if not any_present:
        # For complex conditions, let LLM decide (it handles synonyms)
        return None if is_complex else False

    # Keywords match but condition has complex constraints — defer to LLM
    if is_complex:
        return None

    # All simple keywords present and no complex constraints — match
    all_present = all(kw in desc_lower for kw in keywords)
    if all_present:
        return True

    # Partial match — let LLM decide
    return None


def _llm_match(condition: str, description: str) -> bool:
    """Use LLM to semantically evaluate if an event matches a rule condition.

    Falls back to False if LLM is unavailable.
    """
    prompt = (
        "You are an alert rule evaluator. Determine if the following event "
        "matches the alert condition. Reply with ONLY 'YES' or 'NO'.\n\n"
        f"Alert Condition: {condition}\n\n"
        f"Event Description: {description}\n\n"
        "Does this event match the condition? Reply YES or NO."
    )

    try:
        resp = httpx.post(
            f"{_vlm_api_base()}/chat/completions",
            headers={"Authorization": f"Bearer {_vlm_api_key()}"},
            json={
                "model": _vlm_model(),
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 10,
                "temperature": 0.0,
            },
            timeout=30,
        )
        if resp.status_code != 200:
            logger.warning("LLM rule eval failed: %d", resp.status_code)
            return False

        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip().upper()
        # Strip thinking tags if present
        text = (
            re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip().upper()
        )
        result = "YES" in text
        logger.info(
            "LLM rule eval: condition=%r → %s",
            condition[:60],
            "MATCH" if result else "NO MATCH",
        )
        return result

    except Exception as e:
        logger.warning("LLM rule eval error: %s — falling back to no-match", e)
        return False


def evaluate_rule(condition: str, event_description: str) -> bool:
    """Evaluate whether an event matches a rule condition.

    Two-tier: keyword matching first, then LLM fallback.
    """
    # Fast path: keyword matching
    result = _keyword_match(condition, event_description)
    if result is not None:
        logger.debug(
            "Rule eval (keyword): condition=%r → %s",
            condition[:60],
            "MATCH" if result else "NO MATCH",
        )
        return result

    # Slow path: LLM semantic matching
    return _llm_match(condition, event_description)
