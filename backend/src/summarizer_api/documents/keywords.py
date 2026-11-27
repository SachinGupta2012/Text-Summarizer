"""Deterministic, source-grounded keyword extraction."""

import re

import yake  # type: ignore[import-untyped]

_SPACE = re.compile(r"\s+")


def extract_keywords(text: str, count: int) -> tuple[str, ...]:
    """Return ranked phrases that occur verbatim in the supplied source text."""

    extractor = yake.KeywordExtractor(lan="en", n=3, dedupLim=0.85, top=count * 3)
    candidates = extractor.extract_keywords(text)
    source_lower = _SPACE.sub(" ", text).casefold()
    selected: list[str] = []
    seen: set[str] = set()
    for phrase, _score in candidates:
        cleaned = _SPACE.sub(" ", phrase).strip(" .,:;!?()[]{}\"'")
        key = cleaned.casefold()
        if len(cleaned) < 2 or key in seen or key not in source_lower:
            continue
        selected.append(cleaned)
        seen.add(key)
        if len(selected) == count:
            break
    return tuple(selected)
