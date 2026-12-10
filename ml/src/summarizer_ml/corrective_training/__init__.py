"""Targeted corrective training data and factual acceptance gates."""

from summarizer_ml.corrective_training.cases import frozen_acceptance_cases
from summarizer_ml.corrective_training.dataset import prepare_corrective_selection
from summarizer_ml.corrective_training.evaluation import evaluate_bindings, length_passed
from summarizer_ml.corrective_training.models import (
    BindingEvaluation,
    CorrectiveExample,
    CorrectiveTrainingConfig,
    EntityBinding,
)
from summarizer_ml.corrective_training.prompts import (
    PRODUCTION_SYSTEM_PROMPT,
    WORD_TARGETS,
    build_production_prompt,
)
from summarizer_ml.corrective_training.synthetic import generate_corrective_examples

__all__ = [
    "PRODUCTION_SYSTEM_PROMPT",
    "WORD_TARGETS",
    "BindingEvaluation",
    "CorrectiveExample",
    "CorrectiveTrainingConfig",
    "EntityBinding",
    "build_production_prompt",
    "evaluate_bindings",
    "frozen_acceptance_cases",
    "generate_corrective_examples",
    "length_passed",
    "prepare_corrective_selection",
]
