"""Tests for the bounded real/corrective continuation-training mixture."""

import hashlib
import json
from pathlib import Path

from summarizer_ml.corrective_training import (
    PRODUCTION_SYSTEM_PROMPT,
    CorrectiveTrainingConfig,
    prepare_corrective_selection,
)
from summarizer_ml.fine_tuning import Phase6Config, Phase6RunMode
from summarizer_ml.training_data import (
    ChatMessage,
    ChatRole,
    LengthStatistics,
    Phase4Config,
    Phase4IntegrityGates,
    Phase4Manifest,
    SftExample,
    SourceStrategy,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class Tokenizer:
    """Minimal prefix-compatible chat tokenizer."""

    def __init__(self) -> None:
        self.tokens: dict[str, int] = {}

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]:
        assert tokenize
        values: list[str] = []
        for message in conversation:
            values.extend((f"<{message['role']}>", *message["content"].split()))
        if add_generation_prompt:
            values.append("<assistant>")
        result: list[int] = []
        for value in values:
            self.tokens.setdefault(value, len(self.tokens) + 1)
            result.append(self.tokens[value])
        return result


def _example(split: str, dataset: str, index: int) -> SftExample:
    record_id = _digest(f"{split}:{dataset}:{index}")
    source = (
        f"{dataset} item {index} records 42 units in March and plans 51 units by July. "
        "The result belongs to this item and not to any other organization."
    )
    return SftExample(
        example_id=_digest(f"example:{record_id}"),
        record_id=record_id,
        source_id=f"source:{record_id}",
        group_id=f"group:{record_id}",
        dataset=dataset,
        domain="general_article",
        split=split,
        query_type="document",
        source_strategy=SourceStrategy.COMPLETE,
        prompt=(
            ChatMessage(role=ChatRole.SYSTEM, content="Summarize faithfully."),
            ChatMessage(role=ChatRole.USER, content=f"Summarize.\n<source>\n{source}\n</source>"),
        ),
        completion=(
            ChatMessage(
                role=ChatRole.ASSISTANT,
                content=f"{dataset} item {index} records 42 units and plans 51 units.",
            ),
        ),
        original_source_tokens=30,
        used_source_tokens=30,
        prompt_tokens=35,
        completion_tokens=12,
        total_tokens=47,
    )


def _write_phase4(directory: Path) -> tuple[SftExample, ...]:
    examples = tuple(
        [
            *(_example("train", dataset, index) for dataset in ("a", "b") for index in range(6)),
            *(
                _example("validation", dataset, index)
                for dataset in ("a", "b")
                for index in range(4)
            ),
        ]
    )
    for split in ("train", "validation"):
        path = directory / "shards" / split / f"{split}-00000.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(
                json.dumps(item.model_dump(mode="json"), sort_keys=True) + "\n"
                for item in examples
                if item.split == split
            ),
            encoding="utf-8",
        )
    integrity = Phase4IntegrityGates(
        phase3_integrity_passed=True,
        selection_coverage_complete=True,
        generated_or_excluded_complete=True,
        evaluation_splits_preserved=True,
        train_caps_respected=True,
        split_assignments_preserved=True,
        sequence_limit_violations=0,
        duplicate_example_ids=0,
        duplicate_record_ids=0,
        cross_split_leakage_findings=0,
    )
    manifest = Phase4Manifest(
        config=Phase4Config(),
        phase3_manifest_sha256=_digest("phase3"),
        candidate_records=len(examples),
        selected_records=len(examples),
        generated_examples=len(examples),
        sampling_dropped_records=0,
        phase3_long_target_exclusions=0,
        construction_exclusions=0,
        candidates_by_dataset={},
        candidates_by_split={},
        selected_by_dataset={},
        selected_by_split={},
        examples_by_dataset={},
        examples_by_split={},
        source_strategies={"complete": len(examples)},
        total_token_statistics=LengthStatistics(
            count=len(examples), minimum=47, maximum=47, mean=47, p50=47, p95=47, p99=47
        ),
        integrity=integrity,
        output_artifacts=(),
    )
    (directory / "phase4-manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return examples


def test_targeted_selection_is_mixed_reframed_and_leakage_safe(tmp_path: Path) -> None:
    phase4 = tmp_path / "phase4"
    examples = _write_phase4(phase4)
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(json.dumps({"record_id": examples[0].record_id}) + "\n", encoding="utf-8")
    corrective = CorrectiveTrainingConfig(
        corrective_fraction=0.5,
        smoke_train_records=8,
        smoke_validation_records=4,
        calibration_train_records=32,
        calibration_validation_records=8,
        pilot_train_records=160,
        pilot_validation_records=32,
    )
    training = Phase6Config(
        smoke_train_records=8,
        smoke_validation_records=4,
        calibration_train_records=32,
        calibration_validation_records=8,
        pilot_train_records=160,
    )

    result = prepare_corrective_selection(
        phase4,
        benchmark,
        tmp_path / "selection",
        Tokenizer(),
        corrective,
        training,
        Phase6RunMode.SMOKE,
    )
    train = tuple(
        SftExample.model_validate_json(line)
        for line in result.manifest.train_path.read_text(encoding="utf-8").splitlines()
    )

    assert result.manifest.train_records == 8
    assert result.manifest.validation_records == 4
    corrective_records = sum(
        value
        for key, value in result.manifest.train_by_dataset.items()
        if key.startswith("corrective_")
    )
    assert corrective_records == 4
    assert all(item.prompt[0].content == PRODUCTION_SYSTEM_PROMPT for item in train)
    assert all("<source>" in item.prompt[1].content for item in train)
    assert result.manifest.integrity.benchmark_overlap == 0


def test_recovery_selection_is_general_first_and_uses_balanced_corrections(
    tmp_path: Path,
) -> None:
    phase4 = tmp_path / "phase4"
    examples = _write_phase4(phase4)
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(json.dumps({"record_id": examples[0].record_id}) + "\n", encoding="utf-8")
    corrective = CorrectiveTrainingConfig(
        corrective_fraction=0.25,
        recovery_train_records=8,
        recovery_validation_records=4,
    )
    training = Phase6Config(
        recovery_train_records=8,
        recovery_validation_records=4,
        recovery_steps=2,
    )

    result = prepare_corrective_selection(
        phase4,
        benchmark,
        tmp_path / "recovery-selection",
        Tokenizer(),
        corrective,
        training,
        Phase6RunMode.RECOVERY,
    )
    train = tuple(
        SftExample.model_validate_json(line)
        for line in result.manifest.train_path.read_text(encoding="utf-8").splitlines()
    )
    corrective_records = [item for item in train if item.dataset.startswith("corrective_")]

    assert result.manifest.run_mode is Phase6RunMode.RECOVERY
    assert result.manifest.train_records == 8
    assert result.manifest.validation_records == 4
    assert len(corrective_records) == 2
    assert all("120-180 words" in item.prompt[-1].content for item in corrective_records)
