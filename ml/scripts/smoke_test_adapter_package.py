"""Clean-load one packaged adapter and run a deterministic behavioral smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from summarizer_ml.corrective_training import build_production_prompt
from summarizer_ml.evaluation import verify_model_package
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-directory", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    manifest = verify_model_package(arguments.package_directory, arguments.archive)
    if not torch.cuda.is_available():
        raise RuntimeError("Package smoke testing requires a CUDA GPU.")
    tokenizer = AutoTokenizer.from_pretrained(arguments.package_directory)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        manifest.model_id,
        revision=None if manifest.model_revision == "unknown" else manifest.model_revision,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    loaded_revision = str(getattr(base_model.config, "_commit_hash", None) or "unknown")
    if manifest.model_revision not in {"unknown", loaded_revision}:
        raise RuntimeError(
            f"Base-model revision mismatch: {loaded_revision} != {manifest.model_revision}"
        )
    model = PeftModel.from_pretrained(
        base_model,
        arguments.package_directory,
        is_trainable=False,
    )
    model.eval()
    source = (
        "Northbridge Council approved 12 million units for bridge repairs on 14 March. "
        "Work begins in June, and the council requires monthly safety audits. The council "
        "did not approve the separate Riverside expansion."
    )
    prompt = build_production_prompt(source, "paragraph", 1)
    rendered = tokenizer.apply_chat_template(
        [message.model_dump(mode="json") for message in prompt],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_tensors="pt",
    )
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    input_width = int(encoded["input_ids"].shape[1])
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=128,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0]
    generated_tokens = int(output.shape[0]) - input_width
    summary = tokenizer.decode(output[input_width:], skip_special_tokens=True).strip()
    if not summary:
        raise RuntimeError("Clean-loaded package generated an empty summary.")
    if "Northbridge" not in summary or not any(value in summary for value in ("12", "14 March")):
        raise RuntimeError(f"Clean-loaded package omitted the smoke-test identity: {summary}")
    report = {
        "schema_version": "1.0",
        "package_name": manifest.package_name,
        "model_id": manifest.model_id,
        "model_revision": loaded_revision,
        "adapter_sha256": manifest.adapter_sha256,
        "generated_tokens": generated_tokens,
        "summary": summary,
        "nonempty": True,
        "identity_preserved": True,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
