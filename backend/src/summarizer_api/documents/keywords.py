"""Deterministic, source-grounded keyword extraction."""

import re

import yake  # type: ignore[import-untyped]

_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def _normalized_tokens(phrase: str) -> set[str]:
    tokens: set[str] = set()
    for value in _WORD.findall(phrase.casefold()):
        token = value
        if token.endswith("sses") and len(token) > 6:
            token = token[:-2]
        elif token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
            token = token[:-1]
        tokens.add(token)
    return tokens


def _overlaps_selected(tokens: set[str], selected_tokens: list[set[str]]) -> bool:
    for existing in selected_tokens:
        if not tokens or not existing:
            continue
        overlap = len(tokens & existing)
        union = len(tokens | existing)
        if tokens <= existing or existing <= tokens or overlap / union >= 0.65:
            return True
    return False


def extract_keywords(text: str, count: int) -> tuple[str, ...]:
    """Return ranked phrases that occur verbatim in the supplied source text."""

    extractor = yake.KeywordExtractor(lan="en", n=3, dedupLim=0.75, top=count * 8)
    candidates = extractor.extract_keywords(text)
    source_lower = _SPACE.sub(" ", text).casefold()
    selected: list[str] = []
    selected_tokens: list[set[str]] = []
    token_frequency: dict[str, int] = {}
    seen: set[str] = set()
    for phrase, _score in candidates:
        cleaned = _SPACE.sub(" ", phrase).strip(" .,:;!?()[]{}\"'")
        key = cleaned.casefold()
        tokens = _normalized_tokens(cleaned)
        alpha_ratio = sum(character.isalpha() for character in cleaned) / max(1, len(cleaned))
        if (
            len(cleaned) < 2
            or len(tokens) == 0
            or alpha_ratio < 0.65
            or key in seen
            or key not in source_lower
            or _overlaps_selected(tokens, selected_tokens)
            or any(token_frequency.get(token, 0) >= 2 for token in tokens)
        ):
            continue
        selected.append(cleaned)
        selected_tokens.append(tokens)
        for token in tokens:
            token_frequency[token] = token_frequency.get(token, 0) + 1
        seen.add(key)
        if len(selected) == count:
            break
    return tuple(selected)
