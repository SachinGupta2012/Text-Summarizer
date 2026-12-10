"""Deterministic entity-binding and numeric-fidelity acceptance metrics."""

import math
import re

from summarizer_ml.corrective_training.models import BindingEvaluation, CorrectiveExample
from summarizer_ml.corrective_training.prompts import WORD_TARGETS

_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?%?(?!\w)")


def _numbers(text: str) -> set[str]:
    return {value.replace(",", ".").removesuffix("%") for value in _NUMBER.findall(text)}


def length_passed(length: int, words: int) -> bool:
    """Apply bounded generation tolerance around a requested word-count band."""

    exact_minimum, exact_maximum = WORD_TARGETS[length]
    minimum = math.ceil(exact_minimum * 0.85)
    maximum = math.floor(exact_maximum * 1.10)
    return minimum <= words <= maximum


def evaluate_bindings(example: CorrectiveExample, prediction: str) -> BindingEvaluation:
    """Require each entity and its reference values to co-occur in a local sentence or bullet."""

    segments = [
        value.strip() for value in re.split(r"(?<=[.!?])\s+|\n+", prediction) if value.strip()
    ]
    active_entities_before: list[str | None] = []
    active_entity: str | None = None
    for segment in segments:
        active_entities_before.append(active_entity)
        mentioned = [
            binding.entity
            for binding in example.bindings
            if binding.entity.casefold() in segment.casefold()
        ]
        if len(mentioned) == 1:
            active_entity = mentioned[0]
        elif len(mentioned) > 1:
            active_entity = None

    matched = 0
    for binding in example.bindings:
        if all(
            any(
                expected.casefold() in segment.casefold()
                and (
                    binding.entity.casefold() in segment.casefold()
                    or active_entities_before[index] == binding.entity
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
