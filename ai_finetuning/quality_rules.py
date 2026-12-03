"""Offline answer rubrics. These rules never generate or replace model output."""

import re


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def grade_answer(text, rubric):
    """A transparent preliminary check; accepted test outputs also need review.

    All groups need a matching phrase, allowing alternative wording within a
    group. This is not a general semantic judge and cannot reliably detect all
    negations or subtle factual mistakes. It is used ONLY for offline evaluation.
    """
    normalized = " " + normalize(text) + " "
    words = normalize(text).split()
    matched = [any(" " + normalize(phrase) + " " in normalized for phrase in group)
               for group in rubric["required_any"]]
    forbidden = [phrase for phrase in rubric.get("forbidden", [])
                 if " " + normalize(phrase) + " " in normalized]
    short = 1 <= len(words) <= rubric.get("max_words", 40)
    return {"passed": bool(short and all(matched) and not forbidden),
            "word_count": len(words), "short": short,
            "missing_groups": [group for group, found in zip(rubric["required_any"], matched, strict=True) if not found],
            "forbidden_matches": forbidden}
