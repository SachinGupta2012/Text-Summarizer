"""Pure evidence and quality helpers for the ZeroGPU summarization runtime."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

LengthStatus = Literal["within_target", "under_target", "over_target"]

EVIDENCE_TARGETS = {1: 4, 2: 6, 3: 9, 4: 13, 5: 18}
COVERAGE_TARGETS = {1: 0.55, 2: 0.60, 3: 0.70, 4: 0.75, 5: 0.80}
ZEROGPU_DURATION_CAP_SECONDS = 120
WORD_PATTERN = re.compile(r"\b[\w]+(?:['\u2019\-][\w]+)*\b", flags=re.UNICODE)
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
PAGE_PATTERN = re.compile(r"\[Page\s+(\d+)\]", flags=re.IGNORECASE)
PAGE_BOUNDARY_PATTERN = re.compile(r"(?m)^\[Page\s+(\d+)\]\s*$")
URL_PATTERN = re.compile(r"\b(?:https?://|www\.)?[^\s.]+\.(?:com|org|net|edu)\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(
    r"\b\d+(?:[.,]\d+)?%?\b|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    re.IGNORECASE,
)
NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "with",
}
CATEGORY_RULES = (
    ("certification_evidence", ("certif", "test", "laboratory", "evidence", "standard")),
    ("quantitative_findings", ("quant", "measurement", "result", "statistic", "percentage")),
    ("warranty_obligations", ("warranty", "obligation", "legal", "term", "purchase")),
    ("composition_method", ("composition", "material", "ingredient", "method", "process")),
    ("features_comparisons", ("feature", "comparison", "performance", "benefit", "product")),
    ("decisions_actions", ("decision", "action", "implementation", "recommendation")),
    ("claims_testimonials", ("claim", "testimonial", "marketing", "customer", "environment")),
    ("context", ("context", "overview", "identity", "background")),
)
EXPLICIT_CLAIM_MARKERS = {
    "advertises",
    "claims",
    "marketing",
    "testimonial",
}
PROMOTIONAL_MARKERS = (
    "free of",
    "more breathable",
    "environmentally responsible",
    "non-toxic",
    "nontoxic",
    "best",
    "superior",
    "safe for",
)
NEGATION_MARKERS = {"cannot", "neither", "never", "no", "not", "without"}
PROTECTED_TERMS = {
    "breathable",
    "certified",
    "inch",
    "inches",
    "month",
    "months",
    "percent",
    "thicker",
    "times",
    "warranty",
    "year",
    "years",
}


def estimate_gpu_duration(
    source: str,
    length: int,
    *,
    max_pages_per_chunk: int = 5,
    max_chunks: int = 12,
) -> int:
    """Estimate a free-tier-safe ZeroGPU lease for one summarization request.

    ZeroGPU currently charges a 1.5x reservation for this Space. The previous 180-second cap
    therefore reserved 270 seconds before inference began and was rejected whenever the account
    had less than 4.5 minutes remaining. The lower, workload-scaled reservation reflects measured
    runtimes and leaves quota available for the request instead of reserving the entire day.
    """

    page_count = len(PAGE_BOUNDARY_PATTERN.findall(source))
    estimated_segments = (
        math.ceil(page_count / max_pages_per_chunk)
        if page_count
        else max(1, (len(source) + 8_999) // 9_000)
    )
    estimated_segments = min(max_chunks, estimated_segments)
    requested = 20 + int(length) * 4 + estimated_segments * 12
    return min(ZEROGPU_DURATION_CAP_SECONDS, requested)


@dataclass(frozen=True)
class EvidenceItem:
    """One source-grounded fact retained from one or more chunks."""

    evidence_id: str
    text: str
    category: str
    source_chunks: tuple[int, ...]
    pages: tuple[int, ...]
    is_claim: bool
    source_quote: str = ""


@dataclass(frozen=True)
class QualityAssessment:
    """Deterministic post-generation quality signals."""

    length_status: LengthStatus
    generated_words: int
    coverage_ratio: float
    covered_chunks: int
    total_chunks: int
    uncovered_evidence_ids: tuple[str, ...]
    quality_warnings: tuple[str, ...]
    coverage_target_met: bool

    @property
    def needs_repair(self) -> bool:
        return (
            self.length_status == "under_target"
            or self.covered_chunks < self.total_chunks
            or not self.coverage_target_met
        )


def word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def _normalized_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w%]+", " ", value).strip()


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw_token in WORD_PATTERN.findall(text):
        token = raw_token.casefold()
        if len(token) <= 2 or token in STOP_WORDS:
            continue
        if token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
            token = token[:-1]
        tokens.add(token)
    return tokens


def _number_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    for match in NUMBER_PATTERN.findall(text):
        value = match.casefold().replace(",", "")
        anchors.add(NUMBER_WORDS.get(value, value).rstrip("%"))
    return anchors


def _protected_anchors(text: str) -> set[str]:
    tokens = _content_tokens(text)
    protected = {token for token in tokens if token in PROTECTED_TERMS}
    if "%" in text:
        protected.add("percent")
    protected.update(f"number:{value}" for value in _number_anchors(text))
    protected.update(f"url:{value.casefold()}" for value in URL_PATTERN.findall(text))
    return protected


def _similarity(left: str, right: str) -> float:
    left_tokens = _content_tokens(left)
    right_tokens = _content_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _support_score(left: str, right: str) -> float:
    """Measure containment so concise abstractions can match longer source evidence."""

    left_tokens = _content_tokens(left)
    right_tokens = _content_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))


def _acronyms(text: str) -> set[str]:
    return {value.casefold() for value in re.findall(r"\b[A-Z]{2,}\b", text)}


def _has_negation(text: str) -> bool:
    return bool(set(_normalized_text(text).split()) & NEGATION_MARKERS)


def _segments(text: str, mode: str) -> list[str]:
    if mode == "bullet_points":
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [segment.strip() for segment in SENTENCE_SPLIT_PATTERN.split(text) if segment.strip()]


def _render_segments(segments: list[str], mode: str) -> str:
    if mode == "bullet_points":
        return "\n".join(
            segment if segment.startswith(("-", "*", "•")) else f"- {segment}"
            for segment in segments
        )
    return " ".join(segment.lstrip("-*• ") for segment in segments)


def deduplicate_summary(text: str, mode: str, *, drop_incomplete: bool = False) -> str:
    """Remove only exact repeated sentences while preserving distinct model wording."""

    segments = _segments(text, mode)
    if (
        drop_incomplete
        and mode == "paragraph"
        and len(segments) > 1
        and segments[-1][-1] not in ".!?"
    ):
        segments.pop()

    unique: list[str] = []
    for segment in segments:
        normalized = _normalized_text(segment)
        if not normalized:
            continue
        if any(normalized == _normalized_text(existing) for existing in unique):
            continue
        unique.append(segment)

    return _render_segments(unique, mode) if unique else text.strip()


def _normalize_category(value: str) -> str:
    candidate = value.strip().casefold().replace(" ", "_")
    for category, markers in CATEGORY_RULES:
        if any(marker in candidate for marker in markers):
            return category
    return "other"


def _looks_like_claim(text: str) -> bool:
    normalized = _normalized_text(text)
    tokens = set(normalized.split())
    return bool(tokens & EXPLICIT_CLAIM_MARKERS) or any(
        marker in normalized for marker in PROMOTIONAL_MARKERS
    )


def _quote_is_valid(fact: str, quote: str, source_text: str) -> bool:
    normalized_quote = _normalized_text(quote)
    if word_count(quote) < 4 or normalized_quote not in _normalized_text(source_text):
        return False
    fact_numbers = _number_anchors(fact)
    quote_numbers = _number_anchors(quote)
    fact_urls = {value.casefold() for value in URL_PATTERN.findall(fact)}
    quote_urls = {value.casefold() for value in URL_PATTERN.findall(quote)}
    return fact_numbers <= quote_numbers and fact_urls <= quote_urls


def parse_evidence(
    text: str, chunk_index: int, source_text: str | None = None
) -> list[EvidenceItem]:
    """Parse and optionally source-verify the compact line protocol."""

    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    items: list[EvidenceItem] = []
    for line in raw_lines:
        fields: dict[str, str] = {}
        unkeyed: list[str] = []
        for field in re.split(r"\s+\|\s+", line.lstrip("-*• ")):
            if re.fullmatch(r"E\d+", field, flags=re.IGNORECASE):
                continue
            if "=" in field:
                key, value = field.split("=", 1)
                if key.strip().casefold() in {"page", "category", "claim", "fact", "quote"}:
                    fields[key.strip().casefold()] = value.strip()
                    continue
            unkeyed.append(field.strip())

        fact = fields.get("fact") or " | ".join(value for value in unkeyed if value)
        quote = fields.get("quote", "")
        fact = PAGE_PATTERN.sub("", fact).strip(" -|:")
        if word_count(fact) < 4:
            continue
        if source_text is not None and not _quote_is_valid(fact, quote, source_text):
            continue
        page_values = tuple(
            sorted(
                {
                    int(value)
                    for value in re.findall(r"\d+", fields.get("page", ""))
                    + PAGE_PATTERN.findall(fact)
                }
            )
        )
        explicit_claim = fields.get("claim", "no").casefold() == "yes"
        items.append(
            EvidenceItem(
                evidence_id=f"c{chunk_index}-e{len(items) + 1}",
                text=fact,
                category=_normalize_category(fields.get("category", "other")),
                source_chunks=(chunk_index,),
                pages=page_values,
                is_claim=explicit_claim or _looks_like_claim(fact),
                source_quote=quote,
            )
        )
    return items


def _page_sections(source_text: str) -> list[tuple[int | None, str]]:
    matches = list(PAGE_BOUNDARY_PATTERN.finditer(source_text))
    if not matches:
        return [(None, source_text)]
    sections: list[tuple[int | None, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source_text)
        sections.append((int(match.group(1)), source_text[match.end() : end].strip()))
    return sections


def build_source_chunks(
    source: str,
    encode: Callable[[str], Sequence[int]],
    decode: Callable[[Sequence[int]], str],
    *,
    target_budget: int,
    hard_budget: int,
    max_chunks: int,
    max_pages_per_chunk: int,
    overlap_tokens: int,
) -> list[str]:
    """Build bounded page groups or paragraph-aware token windows."""

    page_blocks = [
        block.strip() for block in re.split(r"(?m)(?=^\[Page\s+\d+\]\s*$)", source) if block.strip()
    ]
    has_pages = len(page_blocks) > 1 and all(
        re.match(r"^\[Page\s+\d+\]", block) for block in page_blocks
    )

    def token_windows(text: str, *, retain_page: bool) -> list[str]:
        page_match = re.match(r"^\[Page\s+(\d+)\]\s*", text)
        body = text[page_match.end() :] if page_match else text
        token_ids = list(encode(body))
        step = max(1, hard_budget - overlap_tokens)
        windows: list[str] = []
        for part, start in enumerate(range(0, len(token_ids), step), start=1):
            decoded = decode(token_ids[start : start + hard_budget]).strip()
            if not decoded:
                continue
            if retain_page and page_match:
                decoded = f"[Page {page_match.group(1)}]\n[Part {part}]\n{decoded}"
            windows.append(decoded)
        return windows

    chunks: list[str] = []
    if has_pages:
        current_blocks: list[str] = []
        current_tokens = 0
        for block in page_blocks:
            block_ids = list(encode(block))
            if len(block_ids) > hard_budget:
                if current_blocks:
                    chunks.append("\n\n".join(current_blocks))
                    current_blocks = []
                    current_tokens = 0
                chunks.extend(token_windows(block, retain_page=True))
                continue
            if current_blocks and (
                len(current_blocks) >= max_pages_per_chunk
                or current_tokens + len(block_ids) > target_budget
            ):
                chunks.append("\n\n".join(current_blocks))
                current_blocks = []
                current_tokens = 0
            current_blocks.append(block)
            current_tokens += len(block_ids)
        if current_blocks:
            chunks.append("\n\n".join(current_blocks))
    else:
        paragraphs = [value.strip() for value in re.split(r"\n\s*\n", source) if value.strip()]
        if len(paragraphs) <= 1:
            chunks = token_windows(source, retain_page=False)
        else:
            current: list[str] = []
            current_tokens = 0
            for paragraph in paragraphs:
                paragraph_ids = list(encode(paragraph))
                if len(paragraph_ids) > hard_budget:
                    if current:
                        chunks.append("\n\n".join(current))
                        current = []
                        current_tokens = 0
                    chunks.extend(token_windows(paragraph, retain_page=False))
                    continue
                if current and current_tokens + len(paragraph_ids) > target_budget:
                    completed = "\n\n".join(current)
                    chunks.append(completed)
                    overlap_ids = list(encode(completed))[-overlap_tokens:]
                    overlap = decode(overlap_ids).strip()
                    current = [overlap] if overlap else []
                    current_tokens = len(overlap_ids)
                current.append(paragraph)
                current_tokens += len(paragraph_ids)
            if current:
                chunks.append("\n\n".join(current))

    if len(chunks) > max_chunks:
        raise ValueError(
            f"This document needs {len(chunks)} chunks; the current limit is {max_chunks}."
        )
    return chunks


def fallback_evidence(source_text: str, chunk_index: int, requested: int) -> list[EvidenceItem]:
    """Select verbatim source sentences when the model does not follow the evidence protocol."""

    by_page: list[tuple[int | None, list[tuple[float, str]]]] = []
    for page, content in _page_sections(source_text):
        candidates: list[tuple[float, str]] = []
        for sentence in SENTENCE_SPLIT_PATTERN.split(content):
            sentence = sentence.strip(" -*•\t")
            words = word_count(sentence)
            if words < 6 or words > 55:
                continue
            alpha_ratio = sum(character.isalpha() for character in sentence) / max(1, len(sentence))
            if alpha_ratio < 0.55:
                continue
            score = min(words, 30) / 30
            score += 0.4 if _number_anchors(sentence) else 0.0
            score += 0.2 if re.search(r"\b[A-Z]{2,}\b", sentence) else 0.0
            candidates.append((score, sentence))
        candidates.sort(key=lambda value: value[0], reverse=True)
        if candidates:
            by_page.append((page, candidates))

    selected: list[tuple[int | None, str]] = []
    for page, candidates in by_page:
        if len(selected) >= requested:
            break
        selected.append((page, candidates[0][1]))
    remaining = sorted(
        (
            (score, page, sentence)
            for page, candidates in by_page
            for score, sentence in candidates[1:]
            if sentence not in {value for _, value in selected}
        ),
        reverse=True,
    )
    for _score, page, sentence in remaining:
        if len(selected) >= requested:
            break
        if all(_similarity(sentence, existing) < 0.82 for _, existing in selected):
            selected.append((page, sentence))

    return [
        EvidenceItem(
            evidence_id=f"c{chunk_index}-e{index}",
            text=sentence,
            category="claims_testimonials" if _looks_like_claim(sentence) else "other",
            source_chunks=(chunk_index,),
            pages=(page,) if page is not None else (),
            is_claim=_looks_like_claim(sentence),
            source_quote=sentence,
        )
        for index, (page, sentence) in enumerate(selected, start=1)
    ]


def _evidence_score(item: EvidenceItem) -> float:
    score = min(word_count(item.text), 32) / 16
    score += 1.0 if item.source_quote else 0.0
    score += 0.7 if _number_anchors(item.text) else 0.0
    score += 0.3 if item.pages else 0.0
    score += 0.3 if item.category != "other" else 0.0
    return score


def merge_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """Merge compatible duplicate facts while retaining provenance and exact source support."""

    merged: list[EvidenceItem] = []
    for item in items:
        item_anchors = _protected_anchors(item.text)
        duplicate_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if _similarity(item.text, existing.text) >= 0.82
                and (
                    not item_anchors
                    or not _protected_anchors(existing.text)
                    or item_anchors == _protected_anchors(existing.text)
                )
            ),
            None,
        )
        if duplicate_index is None:
            merged.append(item)
            continue
        existing = merged[duplicate_index]
        preferred = item if _evidence_score(item) > _evidence_score(existing) else existing
        merged[duplicate_index] = EvidenceItem(
            evidence_id=existing.evidence_id,
            text=preferred.text,
            category=preferred.category,
            source_chunks=tuple(sorted(set(existing.source_chunks + item.source_chunks))),
            pages=tuple(sorted(set(existing.pages + item.pages))),
            is_claim=existing.is_claim or item.is_claim,
            source_quote=preferred.source_quote,
        )
    return merged


def count_evidence_conflicts(items: list[EvidenceItem]) -> int:
    """Count only high-confidence polarity conflicts between otherwise similar facts.

    Different dates, measurements, budgets, or observations are not contradictions merely
    because their wording is similar. Earlier code treated every differing numeric anchor as a
    conflict, producing dozens of false warnings for ordinary reports.
    """

    conflicts = 0
    for index, item in enumerate(items):
        for other in items[index + 1 :]:
            if item.category != other.category:
                continue
            support = _support_score(item.text, other.text)
            polarity_conflict = support >= 0.82 and _has_negation(item.text) != _has_negation(
                other.text
            )
            item_numbers = _number_anchors(item.text)
            other_numbers = _number_anchors(other.text)
            numeric_conflict = (
                support >= 0.75
                and bool(item_numbers)
                and bool(other_numbers)
                and not item_numbers & other_numbers
                and bool(_protected_anchors(item.text) & _protected_anchors(other.text))
            )
            if polarity_conflict or numeric_conflict:
                conflicts += 1
    return conflicts


def _balanced_selection(
    items: list[EvidenceItem], target: int, total_chunks: int
) -> list[EvidenceItem]:
    selected: list[EvidenceItem] = []
    ranked = sorted(items, key=_evidence_score, reverse=True)
    for chunk_index in range(1, total_chunks + 1):
        if len(selected) >= target:
            break
        candidate = next(
            (item for item in ranked if chunk_index in item.source_chunks and item not in selected),
            None,
        )
        if candidate is not None:
            selected.append(candidate)
    categories = {item.category for item in selected}
    for item in ranked:
        if len(selected) >= target:
            break
        if item not in selected and item.category not in categories:
            selected.append(item)
            categories.add(item.category)
    while len(selected) < target:
        remaining = [item for item in ranked if item not in selected]
        if not remaining:
            break
        chunk_counts = Counter(chunk for item in selected for chunk in item.source_chunks)
        category_counts = Counter(item.category for item in selected)
        candidate = max(
            remaining,
            key=lambda item: (
                -min((chunk_counts[chunk] for chunk in item.source_chunks), default=0),
                -category_counts[item.category],
                _evidence_score(item),
            ),
        )
        selected.append(candidate)
    return selected


def select_evidence(
    items: list[EvidenceItem], length: int, total_chunks: int
) -> list[EvidenceItem]:
    """Select a length-scaled, chunk-balanced and category-diverse evidence set."""

    return _balanced_selection(items, max(EVIDENCE_TARGETS[length], total_chunks), total_chunks)


def select_repair_evidence(
    selected: list[EvidenceItem],
    all_evidence: list[EvidenceItem],
    uncovered_ids: set[str],
    word_deficit: int,
    total_chunks: int,
) -> list[EvidenceItem]:
    """Combine uncovered facts with diverse reserve evidence sufficient for the word deficit."""

    uncovered = [item for item in selected if item.evidence_id in uncovered_ids]
    required = max(1 if uncovered_ids else 0, math.ceil(max(0, word_deficit) / 18))
    required = min(len(uncovered), required)
    repair = _balanced_selection(uncovered, required, total_chunks)
    reserve = [item for item in all_evidence if item not in selected and item not in repair]
    reserve_needed = max(0, math.ceil(max(0, word_deficit) / 18) - len(repair))
    additions = _balanced_selection(reserve, reserve_needed, total_chunks)
    return repair + additions


def render_evidence(items: list[EvidenceItem]) -> str:
    """Render source-verified evidence with stable identifiers and provenance."""

    lines: list[str] = []
    for item in items:
        pages = ",".join(str(page) for page in item.pages) or "unknown"
        chunks = ",".join(str(chunk) for chunk in item.source_chunks)
        claim = "yes" if item.is_claim else "no"
        quote = re.sub(r"\s+", " ", item.source_quote).replace("|", ";").strip()
        lines.append(
            f"{item.evidence_id} | pages={pages} | chunks={chunks} | "
            f"category={item.category} | claim={claim} | fact={item.text} | quote={quote}"
        )
    return "\n".join(lines)


def _segment_matches(item: EvidenceItem, segment: str) -> bool:
    evidence_numbers = _number_anchors(item.text + " " + item.source_quote)
    segment_numbers = _number_anchors(segment)
    if evidence_numbers and segment_numbers and not evidence_numbers & segment_numbers:
        return False
    fact_support = _support_score(item.text, segment)
    quote_support = _support_score(item.source_quote, segment) if item.source_quote else 0.0
    return max(fact_support, quote_support) >= 0.28


def filter_unsupported_sentences(
    summary: str,
    evidence: list[EvidenceItem],
    mode: str,
    source_text: str | None = None,
) -> tuple[str, int]:
    """Remove only provable grounding failures while preserving abstractive wording.

    This is intentionally conservative. Lexical similarity and attribution heuristics are useful
    quality signals, but they are not reliable enough to delete a fine-tuned model's sentences.
    """

    kept: list[str] = []
    removed = 0
    support_text = source_text or " ".join(f"{item.text} {item.source_quote}" for item in evidence)
    supported_anchors = _protected_anchors(support_text)
    supported_acronyms = _acronyms(support_text)
    for segment in _segments(summary, mode):
        candidates = [item for item in evidence if _support_score(item.text, segment) >= 0.35]
        segment_anchors = _protected_anchors(segment)
        if segment_anchors and not segment_anchors <= supported_anchors:
            removed += 1
            continue
        if _acronyms(segment) - supported_acronyms:
            removed += 1
            continue
        if (
            "both" in _normalized_text(segment).split()
            and not _has_negation(segment)
            and any(
                "both" in _normalized_text(item.text).split() and _has_negation(item.text)
                for item in candidates
            )
        ):
            removed += 1
            continue
        kept.append(segment)
    return _render_segments(kept, mode), removed


def preserve_model_output(
    original: str,
    filtered: str,
    removed: int,
    mode: str,
    *,
    minimum_retained_ratio: float = 0.60,
) -> tuple[str, int, bool]:
    """Prevent a validator regression from collapsing a substantial model candidate.

    A small number of high-confidence failures may be removed. If filtering would discard more
    than forty percent of the candidate's sentences or words, preserve the model output and mark
    the safeguard as used. This invariant specifically prevents 300-word candidates from becoming
    one-sentence results.
    """

    if removed <= 0:
        return original.strip(), 0, False
    original_segments = _segments(original, mode)
    filtered_segments = _segments(filtered, mode)
    original_words = word_count(original)
    retained_word_ratio = word_count(filtered) / max(1, original_words)
    retained_segment_ratio = len(filtered_segments) / max(1, len(original_segments))
    if (
        not filtered.strip()
        or retained_word_ratio < minimum_retained_ratio
        or retained_segment_ratio < minimum_retained_ratio
    ):
        return original.strip(), 0, True
    return filtered.strip(), removed, False


def combine_summary_and_supplement(current: str, supplement: str, mode: str) -> str:
    """Append one repair supplement without allowing it to replace or shrink the first result."""

    separator = "\n" if mode == "bullet_points" else " "
    combined = deduplicate_summary(f"{current.strip()}{separator}{supplement.strip()}", mode)
    return combined if word_count(combined) >= word_count(current) else current.strip()


def _evidence_is_covered(item: EvidenceItem, summary: str, mode: str) -> bool:
    return any(_segment_matches(item, segment) for segment in _segments(summary, mode))


def trim_summary_to_word_limit(
    summary: str,
    maximum_words: int,
    evidence: list[EvidenceItem],
    mode: str,
) -> str:
    """Trim redundant tail sentences without deleting sole chunk/category coverage."""

    segments = _segments(summary, mode)
    while word_count(_render_segments(segments, mode)) > maximum_words:
        segment_items = [
            [item for item in evidence if _segment_matches(item, segment)] for segment in segments
        ]
        chunk_counts = Counter(
            chunk for matches in segment_items for item in matches for chunk in item.source_chunks
        )
        category_counts = Counter(item.category for matches in segment_items for item in matches)
        removable: list[int] = []
        for index, matches in enumerate(segment_items):
            if all(
                all(chunk_counts[chunk] > 1 for chunk in item.source_chunks)
                and category_counts[item.category] > 1
                for item in matches
            ):
                removable.append(index)
        if not removable:
            break
        del segments[removable[-1]]
    return _render_segments(segments, mode)


def assess_summary(
    summary: str,
    target_words: tuple[int, int],
    evidence: list[EvidenceItem],
    total_chunks: int,
    *,
    hit_token_limit: bool,
    mode: str = "paragraph",
    coverage_target: float = 0.85,
) -> QualityAssessment:
    """Measure range compliance and source-verified evidence coverage."""

    generated_words = word_count(summary)
    minimum, maximum = target_words
    if generated_words < minimum:
        length_status: LengthStatus = "under_target"
    elif generated_words > maximum:
        length_status = "over_target"
    else:
        length_status = "within_target"

    uncovered = [item for item in evidence if not _evidence_is_covered(item, summary, mode)]
    coverage_ratio = 1.0 if not evidence else (len(evidence) - len(uncovered)) / len(evidence)
    covered_chunk_ids = {
        chunk for item in evidence if item not in uncovered for chunk in item.source_chunks
    }
    covered_chunks = total_chunks if not evidence else len(covered_chunk_ids)
    coverage_target_met = coverage_ratio >= coverage_target

    warnings: list[str] = []
    if length_status == "under_target":
        warnings.append(
            f"The grounded summary is shorter than the requested minimum of {minimum} words."
        )
    elif length_status == "over_target":
        warnings.append(f"The summary exceeds the requested maximum of {maximum} words.")
    if covered_chunks < total_chunks:
        warnings.append(f"The summary covers {covered_chunks} of {total_chunks} source chunk(s).")
    if evidence and not coverage_target_met:
        warnings.append(
            f"The summary covers less than {round(coverage_target * 100)}% of the selected "
            "evidence."
        )
    if hit_token_limit:
        warnings.append("Generation reached its token ceiling and may have ended early.")

    return QualityAssessment(
        length_status=length_status,
        generated_words=generated_words,
        coverage_ratio=round(coverage_ratio, 4),
        covered_chunks=covered_chunks,
        total_chunks=total_chunks,
        uncovered_evidence_ids=tuple(item.evidence_id for item in uncovered),
        quality_warnings=tuple(warnings),
        coverage_target_met=coverage_target_met,
    )


def quality_score(assessment: QualityAssessment, target_words: tuple[int, int]) -> float:
    """Rank candidate results while preferring length and verified coverage."""

    minimum, maximum = target_words
    if minimum <= assessment.generated_words <= maximum:
        length_score = 1.0
    elif assessment.generated_words < minimum:
        length_score = assessment.generated_words / max(1, minimum)
    else:
        length_score = max(0.0, 1 - (assessment.generated_words - maximum) / maximum)
    chunk_score = assessment.covered_chunks / max(1, assessment.total_chunks)
    return length_score * 2 + assessment.coverage_ratio * 3 + chunk_score * 2
