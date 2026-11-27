"""ZeroGPU Gradio endpoint for the Phase 8 Qwen3 summarizer package."""

from __future__ import annotations

import hashlib
import json
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import spaces
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ARCHIVE_NAME = "qwen3-summarizer-adapter-v1.tar.gz"
PACKAGE_NAME = "qwen3-summarizer-adapter-v1"
EXTRACTION_ROOT = Path("/tmp/qwen3-summarizer-package")
MAX_SOURCE_CHARACTERS = 100_000
MAX_CHUNKS = 6
CHUNK_OVERLAP_TOKENS = 64
INTERMEDIATE_MAX_NEW_TOKENS = 384
SUMMARY_TOKEN_LIMITS = {1: 128, 2: 256, 3: 384, 4: 512, 5: 768}
SUMMARY_MODES = {"paragraph", "bullet_points"}

SYSTEM_PROMPT = (
    "You are a precise document summarization assistant. Preserve important facts, entities, "
    "decisions, obligations, and conclusions. Do not invent information. Return only the summary."
)

DOMAIN_LABELS = {
    "general_article": "article",
    "long_report": "report",
    "legal_document": "legal document",
    "meeting": "meeting transcript",
    "customer_support": "customer-support conversation",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_package(archive_path: Path) -> Path:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing model package: {archive_path.name}")
    package_directory = EXTRACTION_ROOT / PACKAGE_NAME
    if package_directory.is_dir():
        return package_directory

    EXTRACTION_ROOT.mkdir(parents=True, exist_ok=True)
    root = EXTRACTION_ROOT.resolve()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            destination = (EXTRACTION_ROOT / member.name).resolve()
            if root not in destination.parents and destination != root:
                raise ValueError("The model archive contains an unsafe path.")
            if member.issym() or member.islnk():
                raise ValueError("The model archive contains an unsupported link.")
        archive.extractall(EXTRACTION_ROOT, filter="data")
    if not package_directory.is_dir():
        raise FileNotFoundError("The model archive did not contain the expected package directory.")
    return package_directory


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def _verify_package(package_directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = _load_json(package_directory / "model-manifest.json")
    policy = _load_json(package_directory / "generation-policy.json")
    adapter_path = package_directory / "adapter_model.safetensors"
    actual_adapter_hash = _sha256(adapter_path)
    expected_hashes = {manifest.get("adapter_sha256"), policy.get("adapter_sha256")}
    if expected_hashes != {actual_adapter_hash}:
        raise ValueError("The packaged adapter hash does not match its manifests.")
    if manifest.get("model_id") != policy.get("model_id"):
        raise ValueError("The package contains conflicting base-model identities.")
    return manifest, policy


def _instruction(domain: str, focus: str, mode: str, length: int) -> str:
    label = DOMAIN_LABELS[domain]
    style = (
        "Use clear bullet points, with each bullet containing one grounded fact."
        if mode == "bullet_points"
        else "Write a coherent paragraph summary."
    )
    length_guidance = {
        1: "Keep it very short.",
        2: "Keep it concise.",
        3: "Use a balanced level of detail.",
        4: "Provide a detailed summary.",
        5: "Provide a comprehensive summary while avoiding repetition.",
    }[length]
    if focus:
        task = f"Summarize the following {label} specifically for this request:\n{focus}"
    elif domain == "meeting":
        task = (
            "Summarize the meeting transcript, including key topics, decisions, and action items."
        )
    elif domain == "customer_support":
        task = (
            "Summarize the customer-support conversation, including the customer's issue, "
            "actions taken, and final resolution."
        )
    else:
        task = f"Summarize the following {label}."
    return f"{task}\n{style} {length_guidance}"


@dataclass(frozen=True)
class GeneratedText:
    text: str
    tokens: int


class SummarizerRuntime:
    """Loaded adapter runtime shared by every ZeroGPU invocation."""

    def __init__(self, package_directory: Path) -> None:
        self.manifest, self.policy = _verify_package(package_directory)
        self.model_id = str(self.manifest["model_id"])
        self.max_new_tokens = int(self.policy["max_new_tokens"])
        self.direct_input_token_limit = int(self.policy["direct_input_token_limit"])
        self.adapter_sha256 = str(self.manifest["adapter_sha256"])
        self.tokenizer = AutoTokenizer.from_pretrained(package_directory)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        revision = str(self.manifest.get("model_revision") or "").strip()
        model_options: dict[str, Any] = {
            "dtype": torch.float16,
            "low_cpu_mem_usage": True,
        }
        if revision and revision != "unknown":
            model_options["revision"] = revision
        base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_options)
        self.model = PeftModel.from_pretrained(
            base_model,
            package_directory,
            is_trainable=False,
            torch_device="cpu",
        )
        self.model = self.model.to("cuda").eval()
        self._lock = threading.Lock()

    def _messages(
        self, source: str, domain: str, focus: str, mode: str, length: int
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{_instruction(domain, focus, mode, length)}\n\n<source>\n{source}\n</source>"
                ),
            },
        ]

    def _prompt(self, source: str, domain: str, focus: str, mode: str, length: int) -> str:
        return str(
            self.tokenizer.apply_chat_template(
                self._messages(source, domain, focus, mode, length),
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def _prompt_tokens(self, source: str, domain: str, focus: str, mode: str, length: int) -> int:
        return len(
            self.tokenizer.encode(
                self._prompt(source, domain, focus, mode, length), add_special_tokens=False
            )
        )

    def _generate(
        self,
        source: str,
        domain: str,
        focus: str,
        mode: str,
        length: int,
        limit: int,
    ) -> GeneratedText:
        encoded = self.tokenizer(
            self._prompt(source, domain, focus, mode, length),
            add_special_tokens=False,
            return_tensors="pt",
        )
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        input_width = int(encoded["input_ids"].shape[1])
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                do_sample=bool(self.policy.get("do_sample", False)),
                max_new_tokens=limit,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, input_width:].tolist()
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id in generated:
            generated = generated[: generated.index(eos_token_id) + 1]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not text:
            raise RuntimeError("The model returned an empty summary.")
        return GeneratedText(text=text, tokens=len(generated))

    def _chunks(self, source: str, domain: str, focus: str, mode: str, length: int) -> list[str]:
        source_ids = self.tokenizer.encode(source, add_special_tokens=False)
        overhead = self._prompt_tokens("", domain, focus, mode, length)
        budget = max(512, self.direct_input_token_limit - overhead - 64)
        step = budget - CHUNK_OVERLAP_TOKENS
        chunks = [
            self.tokenizer.decode(source_ids[start : start + budget], skip_special_tokens=True)
            for start in range(0, len(source_ids), step)
        ]
        if len(chunks) > MAX_CHUNKS:
            raise ValueError(
                f"This document needs {len(chunks)} chunks; the current presentation limit is "
                f"{MAX_CHUNKS}. Submit a smaller document."
            )
        return chunks

    def summarize(
        self, source: str, domain: str, focus: str, mode: str, length: int
    ) -> dict[str, Any]:
        source = source.strip()
        focus = focus.strip()
        if len(source) < 50:
            raise ValueError("Enter at least 50 characters to summarize.")
        if len(source) > MAX_SOURCE_CHARACTERS:
            raise ValueError(f"The source exceeds the {MAX_SOURCE_CHARACTERS:,}-character limit.")
        if domain not in DOMAIN_LABELS:
            raise ValueError("Unsupported document domain.")
        if mode not in SUMMARY_MODES:
            raise ValueError("Unsupported summary mode.")
        if length not in SUMMARY_TOKEN_LIMITS:
            raise ValueError("Summary length must be between 1 and 5.")

        source_tokens = len(self.tokenizer.encode(source, add_special_tokens=False))
        routed_to_chunking = (
            self._prompt_tokens(source, domain, focus, mode, length) > self.direct_input_token_limit
        )
        output_limit = min(self.max_new_tokens, SUMMARY_TOKEN_LIMITS[length])
        with self._lock:
            if not routed_to_chunking:
                result = self._generate(source, domain, focus, mode, length, output_limit)
                chunks = 1
            else:
                source_chunks = self._chunks(source, domain, focus, mode, length)
                partials = [
                    self._generate(
                        chunk,
                        domain,
                        focus,
                        "paragraph",
                        3,
                        min(INTERMEDIATE_MAX_NEW_TOKENS, self.max_new_tokens),
                    ).text
                    for chunk in source_chunks
                ]
                synthesis_source = "\n\n".join(
                    f"Partial summary {index}:\n{partial}"
                    for index, partial in enumerate(partials, start=1)
                )
                result = self._generate(synthesis_source, domain, focus, mode, length, output_limit)
                chunks = len(source_chunks)

        return {
            "summary": result.text,
            "model_id": self.model_id,
            "source_tokens": source_tokens,
            "generated_tokens": result.tokens,
            "routed_to_chunking": routed_to_chunking,
            "chunks": chunks,
            "policy_decision": self.policy.get("policy_decision"),
            "adapter_sha256": self.adapter_sha256,
            "mode": mode,
            "length": length,
        }


RUNTIME: SummarizerRuntime | None = None


def estimate_gpu_duration(source: str, domain: str, focus: str, mode: str, length: int) -> int:
    """Reserve realistic GPU time while allowing extra time for long-document chunking."""

    del domain, focus, mode
    estimated_segments = min(MAX_CHUNKS, max(1, (len(source) + 19_999) // 20_000))
    return min(90, 15 + int(length) * 3 + estimated_segments * 10)


@spaces.GPU(duration=estimate_gpu_duration)
def summarize(source: str, domain: str, focus: str, mode: str, length: int) -> dict[str, Any]:
    """Generate one policy-compliant summary on dynamically allocated ZeroGPU hardware."""

    if RUNTIME is None:
        raise gr.Error("The model runtime has not finished loading.")
    try:
        return RUNTIME.summarize(source, domain, focus, mode, int(length))
    except (RuntimeError, ValueError) as error:
        raise gr.Error(str(error)) from error


APP_ROOT = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = _extract_package(APP_ROOT / ARCHIVE_NAME)
RUNTIME = SummarizerRuntime(PACKAGE_DIRECTORY)

demo = gr.Interface(
    fn=summarize,
    inputs=[
        gr.Textbox(label="Document", lines=18, placeholder="Paste the source document here..."),
        gr.Dropdown(
            choices=list(DOMAIN_LABELS),
            value="general_article",
            label="Document type",
        ),
        gr.Textbox(
            label="Optional focus",
            placeholder="For example: decisions, obligations, or a specific question",
        ),
        gr.Radio(
            choices=["paragraph", "bullet_points"],
            value="paragraph",
            label="Summary mode",
        ),
        gr.Slider(minimum=1, maximum=5, step=1, value=3, label="Summary length"),
    ],
    outputs=gr.JSON(label="Summary result"),
    title="Qwen3 Summarizer",
    description="Qwen3-4B with the evaluated Phase 8 QLoRA adapter.",
    api_name="summarize",
)
demo.queue(default_concurrency_limit=1, max_size=8).launch()
