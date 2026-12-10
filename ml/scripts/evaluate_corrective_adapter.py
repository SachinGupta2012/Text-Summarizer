"""Evaluate a candidate adapter on frozen factual and length-control gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from summarizer_ml.corrective_training import (
    CorrectiveTrainingConfig,
    build_production_prompt,
    evaluate_bindings,
    frozen_acceptance_cases,
    generate_corrective_examples,
    length_passed,
)
from summarizer_ml.evaluation import load_benchmark_selection
from summarizer_ml.evaluation.models import BenchmarkExample
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_WORD = re.compile(r"\w+", flags=re.UNICODE)
_SOURCE = re.compile(r"<source>\s*(.*?)\s*</source>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class RetentionExample:
    """One held-out original-dataset example rendered with the production prompt."""

    record_id: str
    dataset: str
    source: str
    reference: str
    mode: str
    length: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--benchmark-selection", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--enforce", action="store_true")
    return parser.parse_args()


def _format_passed(text: str, mode: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if mode == "bullet_points":
        return bool(lines) and all(line.startswith(("-", "*", "•")) for line in lines)
    return not any(line.startswith(("-", "*", "•")) for line in lines)


def _rouge_l(prediction: str, reference: str) -> float:
    predicted = tuple(value.casefold() for value in _WORD.findall(prediction))
    expected = tuple(value.casefold() for value in _WORD.findall(reference))
    if not predicted or not expected:
        return 0.0
    previous = [0] * (len(predicted) + 1)
    for expected_token in expected:
        current = [0]
        for index, predicted_token in enumerate(predicted, start=1):
            if predicted_token == expected_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    overlap = previous[-1]
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def _retention_cases(path: Path, records_per_dataset: int = 3) -> tuple[RetentionExample, ...]:
    grouped: dict[str, list[BenchmarkExample]] = defaultdict(list)
    for example in load_benchmark_selection(path):
        grouped[example.dataset].append(example)
    selected: list[RetentionExample] = []
    for dataset in sorted(grouped):
        ranked = sorted(
            grouped[dataset],
            key=lambda item: hashlib.sha256(
                f"corrective-retention-v1:{item.record_id}".encode()
            ).hexdigest(),
        )
        for example in ranked[:records_per_dataset]:
            match = _SOURCE.search(example.prompt[-1].content)
            if match is None:
                raise ValueError(f"Benchmark example {example.record_id} has no source block.")
            reference = example.reference_summary.strip()
            lines = [line.strip() for line in reference.splitlines() if line.strip()]
            mode = (
                "bullet_points"
                if lines and all(line.startswith(("-", "*", "•")) for line in lines)
                else "paragraph"
            )
            words = len(reference.split())
            length = 1 if words <= 100 else 2 if words <= 180 else 3
            selected.append(
                RetentionExample(
                    record_id=example.record_id,
                    dataset=dataset,
                    source=match.group(1).strip(),
                    reference=reference,
                    mode=mode,
                    length=length,
                )
            )
    return tuple(selected)


def _render_prompts(tokenizer, examples: Sequence[object]) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            [
                message.model_dump(mode="json")
                for message in build_production_prompt(example.source, example.mode, example.length)
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for example in examples
    ]


def _generate_prompts(
    model, tokenizer, prompts: Sequence[str], max_new_tokens: int
) -> tuple[str, ...]:
    encoded = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    input_width = int(encoded["input_ids"].shape[1])
    with torch.inference_mode():
        outputs = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tuple(
        tokenizer.decode(row[input_width:], skip_special_tokens=True).strip() for row in outputs
    )


def _generate_batch(model, tokenizer, examples, max_new_tokens: int) -> tuple[str, ...]:
    return _generate_prompts(
        model,
        tokenizer,
        _render_prompts(tokenizer, examples),
        max_new_tokens,
    )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"Existing evaluation artifact is missing: {path}")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _refresh_predictions(
    examples: Sequence[object], rows: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    by_id = {str(example.example_id): example for example in examples}
    if len(by_id) != len(examples):
        raise RuntimeError("Corrective evaluation examples contain duplicate identifiers.")
    if {str(row["example_id"]) for row in rows} != set(by_id):
        raise RuntimeError("Saved predictions do not match the current frozen evaluation suite.")
    refreshed: list[dict[str, object]] = []
    for row in rows:
        example = by_id[str(row["example_id"])]
        prediction = str(row["prediction"]).strip()
        binding = evaluate_bindings(example, prediction)
        words = len(prediction.split())
        refreshed.append(
            {
                "example_id": example.example_id,
                "scenario": example.scenario,
                "mode": example.mode,
                "length": example.length,
                "prediction": prediction,
                "words": words,
                "length_passed": length_passed(example.length, words),
                "format_passed": _format_passed(prediction, example.mode),
                "rouge_l_f1": _rouge_l(prediction, example.reference_summary),
                "binding": binding.model_dump(mode="json"),
            }
        )
    return refreshed


def _finalize_report(
    arguments: argparse.Namespace,
    config: CorrectiveTrainingConfig,
    predictions: list[dict[str, object]],
    retention_rows: list[dict[str, object]],
    *,
    runtime_seconds: float,
    recalculated: bool,
) -> None:
    binding_accuracy = sum(
        float(row["binding"]["binding_accuracy"])  # type: ignore[index]
        for row in predictions
    ) / len(predictions)
    numeric_precision = sum(
        float(row["binding"]["numeric_precision"])  # type: ignore[index]
        for row in predictions
    ) / len(predictions)
    length_adherence = sum(bool(row["length_passed"]) for row in predictions) / len(predictions)
    format_adherence = sum(bool(row["format_passed"]) for row in predictions) / len(predictions)
    mean_rouge_l = sum(float(row["rouge_l_f1"]) for row in predictions) / len(predictions)
    retention_rouge_l = sum(float(row["rouge_l_f1"]) for row in retention_rows) / len(
        retention_rows
    )
    retention_by_dataset = {
        dataset: sum(
            float(row["rouge_l_f1"]) for row in retention_rows if row["dataset"] == dataset
        )
        / sum(row["dataset"] == dataset for row in retention_rows)
        for dataset in sorted({str(row["dataset"]) for row in retention_rows})
    }
    frozen = [row for row in predictions if str(row["scenario"]).startswith("frozen_")]
    frozen_binding_scores = [
        float(row["binding"]["binding_accuracy"])  # type: ignore[index]
        for row in frozen
    ]
    frozen_binding_accuracy = sum(frozen_binding_scores) / len(frozen_binding_scores)
    frozen_passed = (
        frozen_binding_accuracy >= config.minimum_binding_accuracy
        and min(frozen_binding_scores) >= 0.75
        and all(
            row["binding"]["numeric_precision"] == 1.0  # type: ignore[index]
            for row in frozen
        )
        and all(bool(row["length_passed"]) for row in frozen)
        and all(bool(row["format_passed"]) for row in frozen)
    )
    gates = {
        "binding_accuracy": binding_accuracy >= config.minimum_binding_accuracy,
        "numeric_precision": numeric_precision >= config.minimum_numeric_precision,
        "length_adherence": length_adherence >= config.minimum_length_adherence,
        "format_adherence": format_adherence == 1.0,
        "frozen_cases": frozen_passed,
        "non_empty": all(str(row["prediction"]).strip() for row in predictions),
    }
    report = {
        "schema_version": "1.1",
        "records": len(predictions),
        "adapter_directory": str(arguments.adapter_directory),
        "runtime_seconds": runtime_seconds,
        "recalculated_from_existing_predictions": recalculated,
        "binding_accuracy": binding_accuracy,
        "numeric_precision": numeric_precision,
        "length_adherence": length_adherence,
        "format_adherence": format_adherence,
        "mean_rouge_l_f1": mean_rouge_l,
        "frozen_binding_accuracy": frozen_binding_accuracy,
        "minimum_frozen_binding_accuracy": min(frozen_binding_scores),
        "retention_records": len(retention_rows),
        "retention_rouge_l_f1": retention_rouge_l,
        "retention_rouge_l_by_dataset": retention_by_dataset,
        "gates": gates,
        "accepted": all(gates.values()),
    }
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    (arguments.output_directory / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    (arguments.output_directory / "retention-predictions.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in retention_rows
        ),
        encoding="utf-8",
    )
    (arguments.output_directory / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if arguments.enforce and not report["accepted"]:
        raise RuntimeError("Corrective adapter failed one or more frozen deployment gates.")


def main() -> None:
    arguments = parse_arguments()
    if arguments.batch_size < 1 or arguments.batch_size > 4:
        raise ValueError("Evaluation batch size must be between one and four.")
    config = CorrectiveTrainingConfig.model_validate_json(
        arguments.config.read_text(encoding="utf-8")
    )
    examples = [
        *generate_corrective_examples(
            config.held_out_corrective_records, "test", seed=config.random_seed
        ),
        *frozen_acceptance_cases(),
    ]
    if arguments.reuse_existing:
        existing_report_path = arguments.output_directory / "report.json"
        existing_runtime = 0.0
        if existing_report_path.is_file():
            existing_report = json.loads(existing_report_path.read_text(encoding="utf-8"))
            existing_runtime = float(existing_report.get("runtime_seconds", 0.0))
        predictions = _refresh_predictions(
            examples,
            _read_jsonl(arguments.output_directory / "predictions.jsonl"),
        )
        retention_rows = _read_jsonl(arguments.output_directory / "retention-predictions.jsonl")
        _finalize_report(
            arguments,
            config,
            predictions,
            retention_rows,
            runtime_seconds=existing_runtime,
            recalculated=True,
        )
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Corrective adapter evaluation requires a CUDA GPU.")
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, arguments.adapter_directory, is_trainable=False)
    model.eval()

    predictions: list[dict[str, object]] = []
    started = perf_counter()
    for length in (1, 2, 3):
        group = [example for example in examples if example.length == length]
        maximum_tokens = {1: 192, 2: 320, 3: 512}[length]
        for offset in range(0, len(group), arguments.batch_size):
            batch = group[offset : offset + arguments.batch_size]
            texts = _generate_batch(model, tokenizer, batch, maximum_tokens)
            for example, prediction in zip(batch, texts, strict=True):
                binding = evaluate_bindings(example, prediction)
                words = len(prediction.split())
                predictions.append(
                    {
                        "example_id": example.example_id,
                        "scenario": example.scenario,
                        "mode": example.mode,
                        "length": example.length,
                        "prediction": prediction,
                        "words": words,
                        "length_passed": length_passed(example.length, words),
                        "format_passed": _format_passed(prediction, example.mode),
                        "rouge_l_f1": _rouge_l(prediction, example.reference_summary),
                        "binding": binding.model_dump(mode="json"),
                    }
                )
            print(f"Evaluated {len(predictions):,}/{len(examples):,}", flush=True)

    retention_rows: list[dict[str, object]] = []
    retention_examples = _retention_cases(arguments.benchmark_selection)
    for length in (1, 2, 3):
        group = [example for example in retention_examples if example.length == length]
        maximum_tokens = {1: 192, 2: 320, 3: 512}[length]
        for offset in range(0, len(group), arguments.batch_size):
            batch = group[offset : offset + arguments.batch_size]
            predictions_for_batch = _generate_batch(model, tokenizer, batch, maximum_tokens)
            for example, prediction in zip(batch, predictions_for_batch, strict=True):
                retention_rows.append(
                    {
                        "record_id": example.record_id,
                        "dataset": example.dataset,
                        "prediction": prediction,
                        "rouge_l_f1": _rouge_l(prediction, example.reference),
                    }
                )

    _finalize_report(
        arguments,
        config,
        predictions,
        retention_rows,
        runtime_seconds=perf_counter() - started,
        recalculated=False,
    )


if __name__ == "__main__":
    main()
