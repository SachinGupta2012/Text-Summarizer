"""Deterministic entity-binding and numeric-fidelity acceptance metrics."""

import re

from summarizer_ml.corrective_training.models import BindingEvaluation, CorrectiveExample

_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?%?(?!\w)")


def _numbers(text: str) -> set[str]:
    return {value.replace(",", ".").removesuffix("%") for value in _NUMBER.findall(text)}


def evaluate_bindings(example: CorrectiveExample, prediction: str) -> BindingEvaluation:
    """Require each entity and its reference values to co-occur in a local sentence or bullet."""

    segments = [
        value.strip() for value in re.split(r"(?<=[.!?])\s+|\n+", prediction) if value.strip()
    ]
    active_entities: list[str | None] = []
    active_entity: str | None = None
    for segment in segments:
        mentioned = [
            binding.entity
            for binding in example.bindings
            if binding.entity.casefold() in segment.casefold()
        ]
        if len(mentioned) == 1:
            active_entity = mentioned[0]
        elif len(mentioned) > 1:
            active_entity = None
        active_entities.append(active_entity)

    matched = 0
    for binding in example.bindings:
        if all(
            any(
                expected.casefold() in segment.casefold()
                and (
                    binding.entity.casefold() in segment.casefold()
                    or active_entities[index] == binding.entity
                )
                for index, segment in enumerate(segments)
            )
            for expected in binding.values[:2]
        ):
            matched += 1
    source_numbers = _numbers(example.source)
    prediction_numbers = _numbers(prediction)
    unsupported = tuple(sorted(prediction_numbers - source_numbers))
    supported_count = len(prediction_numbers) - len(unsupported)
    numeric_precision = supported_count / len(prediction_numbers) if prediction_numbers else 1.0
    return BindingEvaluation(
        bindings=len(example.bindings),
        matched_bindings=matched,
        binding_accuracy=matched / len(example.bindings),
        source_numbers=len(source_numbers),
        prediction_numbers=len(prediction_numbers),
        unsupported_numbers=unsupported,
        numeric_precision=numeric_precision,
    )
