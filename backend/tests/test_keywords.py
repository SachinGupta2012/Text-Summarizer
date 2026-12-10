"""Regression tests for diverse, source-grounded keyword selection."""

from __future__ import annotations

from summarizer_api.documents import keywords


class _KeywordExtractor:
    def extract_keywords(self, _text: str) -> list[tuple[str, float]]:
        return [
            ("memory foam mattresses", 0.01),
            ("memory foam", 0.02),
            ("memory foam mattress", 0.03),
            ("Global Organic Textile Standard", 0.04),
            ("25-year warranty", 0.05),
            ("%%%", 0.06),
        ]


def test_keywords_remove_overlapping_variants_and_malformed_phrases(monkeypatch) -> None:
    monkeypatch.setattr(
        keywords.yake,
        "KeywordExtractor",
        lambda **_options: _KeywordExtractor(),
    )
    source = (
        "The memory foam mattresses use material certified under the Global Organic Textile "
        "Standard. Each memory foam mattress includes a 25-year warranty."
    )

    result = keywords.extract_keywords(source, count=10)

    assert result == (
        "memory foam mattresses",
        "Global Organic Textile Standard",
        "25-year warranty",
    )
