"""Leakage-safe real/synthetic selection for targeted adapter continuation."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol

from summarizer_ml.corrective_training.models import CorrectiveExample, CorrectiveTrainingConfig
from summarizer_ml.corrective_training.prompts import build_production_prompt
from summarizer_ml.corrective_training.synthetic import generate_corrective_examples
from summarizer_ml.fine_tuning.models import (
    Phase6Config,
    Phase6RunMode,
    Phase6SelectionIntegrity,
    Phase6SelectionManifest,
    Phase6SelectionResult,
)
from summarizer_ml.training_data.models import (
    ChatMessage,
    ChatRole,
    Phase4Manifest,
    SftExample,
    SourceStrategy,
)

_SOURCE = re.compile(r"<source>\s*(.*?)\s*</source>", re.DOTALL | re.IGNORECASE)


class CorrectiveTokenizer(Protocol):
    """Tokenizer surface used while freezing targeted SFT examples."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> object: ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _token_ids(
    tokenizer: CorrectiveTokenizer,
    messages: tuple[ChatMessage, ...],
    *,
    add_generation_prompt: bool,
) -> tuple[int, ...]:
    raw = tokenizer.apply_chat_template(
        [message.model_dump(mode="json") for message in messages],
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    tolist = getattr(raw, "tolist", None)
    if callable(tolist):
        raw = tolist()
    if not isinstance(raw, list):
        raise ValueError("Tokenizer returned invalid corrective-training token IDs.")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw):
        raise ValueError("Tokenizer returned invalid corrective-training token IDs.")
    return tuple(int(value) for value in raw)


def _iter_phase4_examples(directory: Path) -> Iterator[SftExample]:
    paths = sorted((directory / "shards").glob("*/*.jsonl"))
    if not paths:
        raise FileNotFoundError("Phase 4 SFT shards are missing.")
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield SftExample.model_validate_json(line)


def _source_text(example: SftExample) -> str:
    match = _SOURCE.search(example.prompt[-1].content)
    if match is None or not match.group(1).strip():
        raise ValueError(f"Phase 4 example {example.example_id} has no source block.")
    return match.group(1).strip()


def _summary_text(example: SftExample) -> str:
    if len(example.completion) != 1 or example.completion[0].role is not ChatRole.ASSISTANT:
        raise ValueError(f"Phase 4 example {example.example_id} has an invalid completion.")
    return example.completion[0].content.strip()


def _length_level(summary: str) -> int:
    words = len(summary.split())
    if words <= 100:
        return 1
    if words <= 180:
        return 2
    return 3


def _mode(summary: str) -> str:
    lines = [line.strip() for line in summary.splitlines() if line.strip()]
    if lines and all(line.startswith(("-", "*")) for line in lines):
        return "bullet_points"
    return "paragraph"


def _materialize(
    *,
    identity: str,
    source: str,
    summary: str,
    prompt: tuple[ChatMessage, ...],
    dataset: str,
    domain: str,
    split: str,
    source_id: str,
    group_id: str,
    tokenizer: CorrectiveTokenizer,
    max_sequence_tokens: int,
) -> SftExample | None:
    completion = (ChatMessage(role=ChatRole.ASSISTANT, content=summary),)
    prompt_ids = _token_ids(tokenizer, prompt, add_generation_prompt=True)
    full_ids = _token_ids(tokenizer, (*prompt, *completion), add_generation_prompt=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Corrective completion does not extend its production prompt.")
    if len(full_ids) > max_sequence_tokens:
        return None
    source_tokens = max(1, len(source.split()))
    record_id = _digest(f"record:{identity}")
    return SftExample(
        example_id=_digest(f"example:{identity}"),
        record_id=record_id,
        source_id=source_id,
        group_id=group_id,
        dataset=dataset,
        domain=domain,
        split=split,
        query_type="generic",
        source_strategy=SourceStrategy.COMPLETE,
        prompt=prompt,
        completion=completion,
        original_source_tokens=source_tokens,
        used_source_tokens=source_tokens,
        prompt_tokens=len(prompt_ids),
        completion_tokens=len(full_ids) - len(prompt_ids),
        total_tokens=len(full_ids),
    )


def _reframe_real(
    example: SftExample,
    tokenizer: CorrectiveTokenizer,
    max_sequence_tokens: int,
) -> SftExample | None:
    source = _source_text(example)
    summary = _summary_text(example)
    prompt = build_production_prompt(source, _mode(summary), _length_level(summary))
    return _materialize(
        identity=f"real:{example.record_id}",
        source=source,
        summary=summary,
        prompt=prompt,
        dataset=example.dataset,
        domain="general",
        split=example.split,
        source_id=example.source_id,
        group_id=example.group_id,
        tokenizer=tokenizer,
        max_sequence_tokens=max_sequence_tokens,
    )


def _materialize_corrective(
    example: CorrectiveExample,
    tokenizer: CorrectiveTokenizer,
    max_sequence_tokens: int,
) -> SftExample:
    result = _materialize(
        identity=f"corrective:{example.example_id}",
        source=example.source,
        summary=example.reference_summary,
        prompt=build_production_prompt(example.source, example.mode, example.length),
        dataset=f"corrective_{example.scenario}",
        domain="general",
        split=example.split,
        source_id=example.example_id,
        group_id=f"corrective:{example.example_id}",
        tokenizer=tokenizer,
        max_sequence_tokens=max_sequence_tokens,
    )
    if result is None:
        raise ValueError("A bounded corrective example exceeded the sequence limit.")
    return result


def _rank(seed: int, value: str) -> str:
    return _digest(f"{seed}:{value}")


def _balanced_real(
    examples: Sequence[SftExample], target: int, seed: int
) -> tuple[SftExample, ...]:
    grouped: dict[str, list[SftExample]] = defaultdict(list)
    for example in examples:
        grouped[example.dataset].append(example)
    for dataset in grouped:
        grouped[dataset].sort(key=lambda item: (_rank(seed, item.record_id), item.record_id))
    selected: list[SftExample] = []
    offsets = {dataset: 0 for dataset in grouped}
    while len(selected) < target:
        progressed = False
        for dataset in sorted(grouped):
            offset = offsets[dataset]
            if offset < len(grouped[dataset]):
                selected.append(grouped[dataset][offset])
                offsets[dataset] += 1
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            raise RuntimeError("Insufficient fitting real examples for the requested mixture.")
    return tuple(selected)


def _targets(config: CorrectiveTrainingConfig, mode: Phase6RunMode) -> tuple[int, int]:
    if mode is Phase6RunMode.SMOKE:
        return config.smoke_train_records, config.smoke_validation_records
    if mode is Phase6RunMode.CALIBRATION:
        return config.calibration_train_records, config.calibration_validation_records
    if mode is Phase6RunMode.RECOVERY:
        return config.recovery_train_records, config.recovery_validation_records
    return config.pilot_train_records, config.pilot_validation_records


def _write_jsonl(path: Path, examples: Sequence[SftExample]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for example in examples:
            output.write(
                json.dumps(example.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
            )
            output.write("\n")


def prepare_corrective_selection(
    phase4_directory: Path,
    benchmark_selection_path: Path,
    output_directory: Path,
    tokenizer: CorrectiveTokenizer,
    config: CorrectiveTrainingConfig,
    training_config: Phase6Config,
    run_mode: Phase6RunMode,
) -> Phase6SelectionResult:
    """Freeze a configured general/corrective continuation-training selection."""

    phase4_manifest_path = phase4_directory / "phase4-manifest.json"
    phase4_manifest = Phase4Manifest.model_validate_json(
        phase4_manifest_path.read_text(encoding="utf-8")
    )
    phase4_integrity_passed = all(
        value if type(value) is bool else value == 0
        for value in phase4_manifest.integrity.model_dump().values()
    )
    if not phase4_integrity_passed:
        raise RuntimeError("Phase 4 integrity gates did not pass.")
    benchmark_ids = {
        str(json.loads(line)["record_id"])
        for line in benchmark_selection_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    train_target, validation_target = _targets(config, run_mode)
    train_corrective_count = round(train_target * config.corrective_fraction)
    validation_corrective_count = round(validation_target * config.corrective_fraction)
    real_train_target = train_target - train_corrective_count
    real_validation_target = validation_target - validation_corrective_count

    real_train: list[SftExample] = []
    real_validation: list[SftExample] = []
    for example in _iter_phase4_examples(phase4_directory):
        if example.record_id in benchmark_ids:
            continue
        if example.split not in {"train", "validation"}:
            continue
        reframed = _reframe_real(example, tokenizer, config.max_sequence_tokens)
        if reframed is None:
            continue
        (real_train if example.split == "train" else real_validation).append(reframed)
    selected_train = list(_balanced_real(real_train, real_train_target, config.random_seed))
    selected_validation = list(
        _balanced_real(real_validation, real_validation_target, config.random_seed + 1)
    )
    corrective_length_levels = (2,) if run_mode is Phase6RunMode.RECOVERY else (1, 2, 3)
    selected_train.extend(
        _materialize_corrective(example, tokenizer, config.max_sequence_tokens)
        for example in generate_corrective_examples(
            train_corrective_count,
            "train",
            seed=config.random_seed,
            length_levels=corrective_length_levels,
        )
    )
    selected_validation.extend(
        _materialize_corrective(example, tokenizer, config.max_sequence_tokens)
        for example in generate_corrective_examples(
            validation_corrective_count,
            "validation",
            seed=config.random_seed,
            length_levels=corrective_length_levels,
        )
    )
    selected_train.sort(
        key=lambda item: (_rank(config.random_seed, item.record_id), item.record_id)
    )
    selected_validation.sort(
        key=lambda item: (_rank(config.random_seed + 1, item.record_id), item.record_id)
    )

    train_ids = {example.record_id for example in selected_train}
    validation_ids = {example.record_id for example in selected_validation}
    if train_ids & validation_ids:
        raise RuntimeError("Corrective train and validation selections overlap.")
    output_directory.mkdir(parents=True, exist_ok=True)
    train_path = output_directory / "train.jsonl"
    validation_path = output_directory / "validation.jsonl"
    manifest_path = output_directory / "selection-manifest.json"
    _write_jsonl(train_path, selected_train)
    _write_jsonl(validation_path, selected_validation)
    config_hash = _digest(
        json.dumps(
            {
                "corrective": config.model_dump(mode="json"),
                "training": training_config.model_dump(mode="json"),
                "mode": run_mode.value,
            },
            sort_keys=True,
        )
    )
    manifest = Phase6SelectionManifest(
        run_mode=run_mode,
        config_sha256=config_hash,
        phase4_manifest_sha256=_sha256(phase4_manifest_path),
        benchmark_selection_sha256=_sha256(benchmark_selection_path),
        train_records=len(selected_train),
        validation_records=len(selected_validation),
        train_by_dataset=dict(sorted(Counter(item.dataset for item in selected_train).items())),
        validation_by_dataset=dict(
            sorted(Counter(item.dataset for item in selected_validation).items())
        ),
        train_tokens=sum(item.total_tokens for item in selected_train),
        validation_tokens=sum(item.total_tokens for item in selected_validation),
        train_path=train_path,
        validation_path=validation_path,
        integrity=Phase6SelectionIntegrity(
            phase4_integrity_passed=phase4_integrity_passed,
            training_uses_only_train_split=all(item.split == "train" for item in selected_train),
            validation_uses_only_validation_split=all(
                item.split == "validation" for item in selected_validation
            ),
            record_ids_unique=len(train_ids | validation_ids)
            == len(selected_train) + len(selected_validation),
            example_ids_unique=len(
                {item.example_id for item in (*selected_train, *selected_validation)}
            )
            == len(selected_train) + len(selected_validation),
            train_validation_overlap=0,
            benchmark_overlap_checked=True,
            benchmark_overlap=len(train_ids & benchmark_ids),
        ),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return Phase6SelectionResult(output_directory=output_directory, manifest=manifest)
