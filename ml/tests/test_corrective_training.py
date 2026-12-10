"""Tests for targeted factual-consistency training and acceptance gates."""

from summarizer_ml.corrective_training import (
    PRODUCTION_SYSTEM_PROMPT,
    WORD_TARGETS,
    build_production_prompt,
    evaluate_bindings,
    frozen_acceptance_cases,
    generate_corrective_examples,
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
