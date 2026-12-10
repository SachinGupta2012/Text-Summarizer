"""Tests for targeted factual-consistency training and acceptance gates."""

from summarizer_ml.corrective_training import (
    PRODUCTION_SYSTEM_PROMPT,
    WORD_TARGETS,
    build_production_prompt,
    evaluate_bindings,
    frozen_acceptance_cases,
    generate_corrective_examples,
    length_passed,
)


def test_corrective_splits_are_deterministic_and_disjoint() -> None:
    train = generate_corrective_examples(12, "train", seed=73)
    repeated = generate_corrective_examples(12, "train", seed=73)
    validation = generate_corrective_examples(12, "validation", seed=73)

    assert train == repeated
    assert not {item.example_id for item in train} & {item.example_id for item in validation}
    assert {item.scenario for item in train} == {"qualification", "finance", "operations"}


def test_corrective_references_preserve_all_entity_bindings_and_length_levels() -> None:
    examples = generate_corrective_examples(9, "test", seed=81)

    for example in examples:
        evaluation = evaluate_bindings(example, example.reference_summary)
        minimum, maximum = WORD_TARGETS[example.length]
        words = len(example.reference_summary.split())
        assert evaluation.binding_accuracy == 1.0
        assert evaluation.numeric_precision == 1.0
        assert minimum <= words <= maximum


def test_binding_gate_detects_entity_swap_and_unsupported_number() -> None:
    example = generate_corrective_examples(1, "test", seed=91)[0]
    first, second = example.bindings[:2]
    corrupted = (
        f"{first.entity} is at {second.values[0]} and can reach {second.values[1]}. "
        f"{second.entity} is at 999.99%."
    )

    evaluation = evaluate_bindings(example, corrupted)

    assert evaluation.binding_accuracy < 1.0
    assert "999.99" in evaluation.unsupported_numbers
    assert evaluation.numeric_precision < 1.0


def test_binding_gate_tracks_entity_across_follow_up_sentences() -> None:
    example = generate_corrective_examples(1, "test", seed=92)[0]
    first = example.bindings[0]
    prediction = (
        f"{first.entity} currently records {first.values[0]}. "
        f"Its projected result is {first.values[1]}."
    )

    evaluation = evaluate_bindings(example, prediction)

    assert evaluation.matched_bindings == 1
    assert evaluation.numeric_precision == 1.0


def test_numeric_gate_treats_a_missing_percent_sign_as_a_unit_error_not_hallucination() -> None:
    example = generate_corrective_examples(1, "test", seed=93)[0]
    first = example.bindings[0]
    prediction = (
        f"{first.entity} currently records {first.values[0].removesuffix('%')}. "
        f"Its projected result is {first.values[1].removesuffix('%')}."
    )

    evaluation = evaluate_bindings(example, prediction)

    assert evaluation.binding_accuracy < 1.0
    assert evaluation.unsupported_numbers == ()
    assert evaluation.numeric_precision == 1.0


def test_recovery_corrective_examples_use_balanced_length_only() -> None:
    examples = generate_corrective_examples(
        6,
        "train",
        seed=94,
        length_levels=(2,),
    )

    assert {example.length for example in examples} == {2}


def test_length_gate_allows_bounded_generation_variance() -> None:
    assert length_passed(2, 102)
    assert length_passed(2, 196)
    assert not length_passed(2, 76)
    assert not length_passed(2, 199)


def test_production_prompt_freezes_mode_length_and_factual_controls() -> None:
    prompt = build_production_prompt(
        "Aster records 61.25% and Boreal records 52.10%.",
        "bullet_points",
        2,
    )

    assert prompt[0].content == PRODUCTION_SYSTEM_PROMPT
    assert "120-180 words" in prompt[1].content
    assert "bullet points" in prompt[1].content
    assert "attached to the correct entity" in prompt[1].content
    assert "<source>" in prompt[1].content


def test_frozen_wtc_reference_passes_all_predeployment_gates() -> None:
    scenarios = set()
    for example in frozen_acceptance_cases():
        evaluation = evaluate_bindings(example, example.reference_summary)
        minimum, maximum = WORD_TARGETS[example.length]
        scenarios.add(example.scenario)

        assert minimum <= len(example.reference_summary.split()) <= maximum
        assert evaluation.binding_accuracy == 1.0
        assert evaluation.numeric_precision == 1.0
    assert scenarios == {
        "frozen_finance",
        "frozen_municipal_review",
        "frozen_operations",
        "frozen_research_claims",
        "frozen_wtc_qualification",
    }


def test_frozen_gate_scores_faithful_paraphrases_and_one_bounded_omission() -> None:
    cases = {example.scenario: example for example in frozen_acceptance_cases()}
    predictions = {
        "frozen_research_claims": (
            "Aster Labs claims its controller reduced household energy use by 18% in a "
            "company-funded trial. The university team reviewed 120 households and confirmed "
            "the measured difference, but found no causal link because participants were not "
            "randomly assigned and weather conditions differed. The regulator said the "
            "controller is not certified for the proposed 2027 rebate programme."
        ),
        "frozen_municipal_review": (
            "Lakewood began a review after residents reported inconsistent access. The committee "
            "examined requests from 42 neighborhoods and proposed 21 million units. The committee "
            "recommended a limited second pilot and no citywide decision until independent review."
        ),
        "frozen_wtc_qualification": (
            "South Africa lead with 77.78% PCT. If they win only two Tests and draw two, they "
            "finish on 69.05%, which New Zealand at 70.83% and Australia at 69.70% can surpass. "
            "Australia can beat New Zealand 4-0. Six wins and a draw, including a 2-1 win in "
            "Australia, put New Zealand ahead. Even a 5-0 win leaves India on 62.96%."
        ),
    }

    research = evaluate_bindings(
        cases["frozen_research_claims"], predictions["frozen_research_claims"]
    )
    municipal = evaluate_bindings(
        cases["frozen_municipal_review"], predictions["frozen_municipal_review"]
    )
    wtc = evaluate_bindings(
        cases["frozen_wtc_qualification"], predictions["frozen_wtc_qualification"]
    )

    assert research.binding_accuracy == 1.0
    assert municipal.binding_accuracy == 1.0
    assert wtc.binding_accuracy == 0.75
    assert research.numeric_precision == municipal.numeric_precision == wtc.numeric_precision == 1.0
