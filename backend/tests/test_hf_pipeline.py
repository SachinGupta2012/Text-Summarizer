"""Pure tests for the deployed long-document evidence pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

SPACE_DIRECTORY = Path(__file__).parents[1] / "huggingface-space"
sys.path.insert(0, str(SPACE_DIRECTORY))

from pipeline import (  # noqa: E402
    EvidenceItem,
    assess_summary,
    build_source_chunks,
    combine_summary_and_supplement,
    count_evidence_conflicts,
    deduplicate_summary,
    estimate_gpu_duration,
    fallback_evidence,
    filter_unsupported_sentences,
    merge_evidence,
    parse_evidence,
    preserve_model_output,
    select_evidence,
    select_repair_evidence,
    word_count,
)


def _item(identifier: str, text: str, chunk: int, category: str = "facts") -> EvidenceItem:
    return EvidenceItem(
        evidence_id=identifier,
        text=text,
        category=category,
        source_chunks=(chunk,),
        pages=(chunk,),
        is_claim=False,
    )


def test_evidence_parser_preserves_claim_and_page_provenance() -> None:
    items = parse_evidence(
        "E1 | page=12 | category=testing | claim=yes | "
        "Essentia states that laboratory testing found only trace emissions.\n"
        "E2 | page=16 | category=support | claim=no | "
        "The pressure measurement was 12.25 mmHg for the tested configuration.",
        chunk_index=2,
    )

    assert len(items) == 2
    assert items[0].pages == (12,)
    assert items[0].source_chunks == (2,)
    assert items[0].is_claim is True
    assert items[1].category == "other"


def test_evidence_parser_requires_a_verbatim_quote_and_matching_numbers() -> None:
    source = "[Page 4]\nEssentia states its foam is 80% more breathable than traditional foam."
    valid = parse_evidence(
        "E1 | page=4 | category=features | claim=yes | "
        "fact=Essentia states its foam is 80% more breathable than traditional foam. | "
        "quote=Essentia states its foam is 80% more breathable than traditional foam.",
        1,
        source,
    )
    altered = parse_evidence(
        "E1 | page=4 | category=features | claim=yes | "
        "fact=Essentia states its foam is 8 times more breathable than traditional foam. | "
        "quote=Essentia states its foam is 80% more breathable than traditional foam.",
        1,
        source,
    )

    assert len(valid) == 1
    assert altered == []


def test_page_aware_chunking_caps_groups_at_five_pages() -> None:
    source = "\n\n".join(
        f"[Page {page}]\n" + " ".join(f"page{page}word{word}" for word in range(12))
        for page in range(1, 31)
    )
    chunks = build_source_chunks(
        source,
        lambda value: value.split(),
        lambda values: " ".join(values),
        target_budget=1_800,
        hard_budget=2_400,
        max_chunks=12,
        max_pages_per_chunk=5,
        overlap_tokens=2,
    )

    assert len(chunks) == 6
    assert all(chunk.count("[Page ") == 5 for chunk in chunks)
    assert "[Page 1]" in chunks[0]
    assert "[Page 30]" in chunks[-1]


def test_long_document_gpu_duration_stays_inside_free_tier_cap() -> None:
    source = "\n\n".join(
        f"[Page {page}]\nSubstantive source text for page {page}." for page in range(1, 31)
    )

    assert estimate_gpu_duration(source, 5) == 112
    assert estimate_gpu_duration("A short source document." * 4, 1) == 36


def test_fallback_evidence_retains_every_substantive_page() -> None:
    source = "\n\n".join(
        f"[Page {page}]\nThe report records a distinct supported finding for page {page}."
        for page in range(1, 4)
    )

    evidence = fallback_evidence(source, chunk_index=1, requested=3)

    assert {page for item in evidence for page in item.pages} == {1, 2, 3}


def test_merge_and_selection_preserve_every_source_chunk() -> None:
    evidence = [
        _item("c1-e1", "The report approved a twelve million dollar budget.", 1, "budget"),
        _item("c1-e2", "A budget of twelve million dollars was approved.", 1, "budget"),
        _item("c2-e1", "Implementation begins in January and lasts eighteen months.", 2),
        _item("c3-e1", "Progress reports will be published every three months.", 3),
    ]

    merged = merge_evidence(evidence)
    selected = select_evidence(merged, length=3, total_chunks=3)

    assert len(merged) == 3
    assert {chunk for item in selected for chunk in item.source_chunks} == {1, 2, 3}


def test_merge_does_not_collapse_conflicting_numeric_comparisons() -> None:
    evidence = [
        _item("c1-e1", "Essentia states the foam is 80% more breathable.", 1, "features"),
        _item("c2-e1", "Essentia states the foam is 8 times more breathable.", 2, "features"),
    ]

    assert len(merge_evidence(evidence)) == 2
    assert count_evidence_conflicts(evidence) == 1


def test_comprehensive_selection_uses_its_full_quota_and_all_chunks() -> None:
    evidence = [
        _item(
            f"c{index % 6 + 1}-e{index}",
            f"Distinct supported evidence item number {index} describes finding {index}.",
            index % 6 + 1,
            ("testing", "warranty", "features", "context")[index % 4],
        )
        for index in range(40)
    ]

    selected = select_evidence(evidence, length=5, total_chunks=6)

    assert len(selected) == 18
    assert {chunk for item in selected for chunk in item.source_chunks} == set(range(1, 7))


def test_balanced_and_detailed_modes_select_meaningfully_different_fact_counts() -> None:
    evidence = [
        _item(
            f"c{index % 3 + 1}-e{index}",
            f"Distinct supported evidence item number {index} describes finding {index}.",
            index % 3 + 1,
        )
        for index in range(20)
    ]

    balanced = select_evidence(evidence, length=3, total_chunks=3)
    detailed = select_evidence(evidence, length=4, total_chunks=3)

    assert len(balanced) == 9
    assert len(detailed) == 13
    assert len(detailed) - len(balanced) == 4


def test_summary_deduplication_removes_only_exact_fact_loops() -> None:
    text = (
        "The company says the foam passed GreenGuard testing. "
        "The company says the foam passed GreenGuard testing. "
        "The company says its foam passed the GreenGuard test. "
        "The document also describes a twenty-year warranty."
    )

    result = deduplicate_summary(text, "paragraph")

    assert result.count("The company says the foam passed GreenGuard testing.") == 1
    assert "The company says its foam passed the GreenGuard test." in result
    assert "twenty-year warranty" in result


def test_quality_gate_requests_one_repair_for_short_cross_chunk_output() -> None:
    evidence = [
        _item("c1-e1", "The company describes natural foam ingredients and certifications.", 1),
        _item("c2-e1", "The document compares pressure relief measurements across products.", 2),
        _item("c3-e1", "The buyer guide explains density and firmness measurements.", 3),
    ]

    result = assess_summary(
        "The company describes natural foam ingredients and certifications.",
        (320, 400),
        evidence,
        total_chunks=3,
        hit_token_limit=False,
    )

    assert result.length_status == "under_target"
    assert result.covered_chunks == 1
    assert result.needs_repair is True
    assert result.uncovered_evidence_ids == ("c2-e1", "c3-e1")


def test_quality_gate_accepts_grounded_output_inside_target() -> None:
    evidence = [
        _item("c1-e1", "The council approved twenty electric buses.", 1),
        _item("c2-e1", "Implementation starts in January.", 2),
    ]
    summary = (
        "The council approved twenty electric buses as part of the transport plan, while "
        "implementation starts in January. The work expands routes and peak-hour service, "
        "with regular progress reporting planned throughout delivery."
    )

    result = assess_summary(
        summary,
        (25, 60),
        evidence,
        total_chunks=2,
        hit_token_limit=False,
    )

    assert result.length_status == "within_target"
    assert result.covered_chunks == 2
    assert result.coverage_ratio == 1.0
    assert result.needs_repair is False


def test_quality_gate_does_not_repair_when_requested_coverage_is_met() -> None:
    evidence = [
        _item("c1-e1", "South Africa lead with 77.78 percent PCT.", 1),
        _item("c1-e2", "Three wins take South Africa above 70 percent.", 1),
        _item("c1-e3", "Australia qualify with a 4-0 win and a draw in India.", 1),
        _item("c1-e4", "India can finish on 62.96 percent.", 1),
    ]
    summary = (
        "South Africa lead with 77.78 percent PCT. Three wins take South Africa above "
        "70 percent. Australia qualify with a 4-0 win and a draw in India."
    )

    result = assess_summary(
        summary,
        (20, 80),
        evidence,
        total_chunks=1,
        hit_token_limit=False,
        coverage_target=0.75,
    )

    assert result.coverage_ratio == 0.75
    assert result.uncovered_evidence_ids == ("c1-e4",)
    assert result.needs_repair is False


def test_repair_uses_uncovered_and_reserve_evidence_for_word_deficit() -> None:
    selected = [
        _item(f"c{index}-e1", f"Selected grounded fact number {index}.", index)
        for index in range(1, 4)
    ]
    reserve = [
        _item(f"c{index}-e2", f"Additional grounded detail number {index}.", index)
        for index in range(1, 4)
    ]

    repair = select_repair_evidence(
        selected,
        selected + reserve,
        {"c2-e1"},
        word_deficit=48,
        total_chunks=3,
    )

    assert selected[1] in repair
    assert len(repair) == 3
    assert any(item in reserve for item in repair)


def test_repair_supplement_is_additive_and_deduplicated() -> None:
    current = "The report identifies the certified material used in the product."
    supplement = (
        "The report identifies the certified material used in the product. "
        "The document also describes the warranty terms."
    )

    combined = combine_summary_and_supplement(current, supplement, "paragraph")

    assert word_count(combined) > word_count(current)
    assert combined.count("certified material") == 1
    assert "warranty terms" in combined


def test_bullet_repair_preserves_one_bullet_per_line() -> None:
    combined = combine_summary_and_supplement(
        "- The report identifies the certified material.",
        "- The document describes the warranty terms.",
        "bullet_points",
    )

    assert combined.splitlines() == [
        "- The report identifies the certified material.",
        "- The document describes the warranty terms.",
    ]


def test_numeric_and_unattributed_claim_filter_rejects_unsupported_sentence() -> None:
    evidence = [
        EvidenceItem(
            evidence_id="c1-e1",
            text="Essentia states its foam is 80% more breathable than traditional foam.",
            category="features_comparisons",
            source_chunks=(1,),
            pages=(4,),
            is_claim=True,
            source_quote="Essentia states its foam is 80% more breathable than traditional foam.",
        )
    ]
    summary = (
        "The foam is 8 times more breathable than traditional foam. "
        "Essentia states its foam is 80% more breathable than traditional foam."
    )

    filtered, removed = filter_unsupported_sentences(summary, evidence, "paragraph")

    assert removed == 1
    assert "8 times" not in filtered
    assert "Essentia states" in filtered


def test_source_grounding_preserves_wtc_scenarios_and_removes_invented_icc_label() -> None:
    source = (
        "South Africa are at the top with 77.78% PCT. Three wins in five Tests take them "
        "past 70%, which either Australia or New Zealand can surpass, but not both. Australia "
        "qualify if they beat New Zealand 4-0 and draw in India. "
        "New Zealand can use a 2-1 series win in Australia. India finish on 62.96% with a "
        "5-0 win but need New Zealand to collect no more than 60 points. WTC qualification "
        "depends on these remaining series."
    )
    evidence = fallback_evidence(source, chunk_index=1, requested=8)
    summary = (
        "South Africa lead the ICC Test rankings. "
        "Australia and New Zealand can both surpass South Africa. "
        "South Africa have 77.78% PCT and three wins in five Tests take them past 70%. "
        "Australia can qualify by beating New Zealand 4-0 and drawing in India. "
        "New Zealand's route includes a 2-1 series win in Australia. "
        "India reach 62.96% with a 5-0 win but need New Zealand to stay at 60 points or fewer."
    )

    filtered, removed = filter_unsupported_sentences(
        summary, evidence, "paragraph", source_text=source
    )

    assert removed == 2
    assert "ICC Test rankings" not in filtered
    assert "can both surpass" not in filtered
    assert "77.78% PCT" in filtered
    assert "4-0" in filtered
    assert "62.96%" in filtered


def test_grounding_filter_preserves_neutral_abstractive_reporting_sentences() -> None:
    source = (
        "Residents reported inconsistent access to municipal services. The planning committee "
        "reviewed requests from 42 neighborhoods and proposed staff training and online portals."
    )
    evidence = [
        EvidenceItem(
            evidence_id="c1-e1",
            text="Residents reported inconsistent access to municipal services.",
            category="context",
            source_chunks=(1,),
            pages=(),
            is_claim=True,
            source_quote="Residents reported inconsistent access to municipal services.",
        ),
        EvidenceItem(
            evidence_id="c1-e2",
            text=(
                "The planning committee reviewed requests from 42 neighborhoods and proposed "
                "staff training and online portals."
            ),
            category="decisions_actions",
            source_chunks=(1,),
            pages=(),
            is_claim=False,
            source_quote=(
                "The planning committee reviewed requests from 42 neighborhoods and proposed "
                "staff training and online portals."
            ),
        ),
    ]
    summary = (
        "Residents experienced uneven access to local services. The committee examined requests "
        "across 42 neighborhoods and considered digital portals and employee training."
    )

    filtered, removed = filter_unsupported_sentences(summary, evidence, "paragraph", source)

    assert removed == 0
    assert filtered == summary


def test_model_output_safeguard_prevents_catastrophic_summary_collapse() -> None:
    original = " ".join(
        f"The report contains grounded finding number {index}." for index in range(1, 13)
    )
    filtered = "The report contains grounded finding number 12."

    chosen, removed, safeguard_used = preserve_model_output(
        original, filtered, removed=11, mode="paragraph"
    )

    assert chosen == original
    assert removed == 0
    assert safeguard_used is True


def test_conflict_counter_does_not_treat_distinct_measurements_as_contradictions() -> None:
    evidence = [
        _item("c1-e1", "The committee reviewed 42 neighborhoods in 2020.", 1, "context"),
        _item("c2-e1", "The committee approved 21 million units in 2021.", 2, "context"),
        _item("c3-e1", "The committee interviewed 65 residents in 2022.", 3, "context"),
    ]

    assert count_evidence_conflicts(evidence) == 0
