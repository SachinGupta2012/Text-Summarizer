"""Contracts for targeted factual-consistency correction and acceptance testing."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SummaryMode = Literal["paragraph", "bullet_points"]
CorrectiveSplit = Literal["train", "validation", "test"]


class EntityBinding(BaseModel):
    """Values that must remain associated with one source entity."""

    model_config = ConfigDict(frozen=True)

    entity: str = Field(min_length=1)
    values: tuple[str, ...] = Field(min_length=1)


class CorrectiveExample(BaseModel):
    """One deterministic production-prompt training or evaluation example."""

    model_config = ConfigDict(frozen=True)

    example_id: str = Field(min_length=64, max_length=64)
    split: CorrectiveSplit
    scenario: str
    mode: SummaryMode
    length: int = Field(ge=1, le=3)
    source: str = Field(min_length=50)
    reference_summary: str = Field(min_length=20)
    bindings: tuple[EntityBinding, ...] = Field(min_length=2)


class BindingEvaluation(BaseModel):
    """Deterministic entity and numeric fidelity measurements."""

    model_config = ConfigDict(frozen=True)

    bindings: int = Field(ge=1)
    matched_bindings: int = Field(ge=0)
    binding_accuracy: float = Field(ge=0, le=1)
    source_numbers: int = Field(ge=0)
    prediction_numbers: int = Field(ge=0)
    unsupported_numbers: tuple[str, ...] = ()
    numeric_precision: float = Field(ge=0, le=1)


class CorrectiveTrainingConfig(BaseModel):
    """Bounded continuation-training and held-out evaluation policy."""

    model_config = ConfigDict(frozen=True)

    model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    random_seed: int = Field(default=73, ge=0)
    corrective_fraction: float = Field(default=0.30, gt=0, lt=1)
    smoke_train_records: int = Field(default=32, ge=8)
    smoke_validation_records: int = Field(default=16, ge=4)
    calibration_train_records: int = Field(default=160, ge=32)
    calibration_validation_records: int = Field(default=32, ge=8)
    pilot_train_records: int = Field(default=1_200, ge=160)
    pilot_validation_records: int = Field(default=180, ge=32)
    recovery_train_records: int = Field(default=320, ge=4)
    recovery_validation_records: int = Field(default=64, ge=1)
    held_out_corrective_records: int = Field(default=90, ge=30)
    max_sequence_tokens: int = Field(default=4_096, ge=512)
    minimum_binding_accuracy: float = Field(default=0.95, ge=0, le=1)
    minimum_numeric_precision: float = Field(default=1.0, ge=0, le=1)
    minimum_length_adherence: float = Field(default=0.90, ge=0, le=1)
