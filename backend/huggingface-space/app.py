"""ZeroGPU Gradio endpoint for the Phase 8 Qwen3 summarizer package."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tarfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import gradio as gr
import spaces
import torch
from peft import PeftModel
from pipeline import (
    COVERAGE_TARGETS,
    EVIDENCE_TARGETS,
    EvidenceItem,
    assess_summary,
    build_source_chunks,
    combine_summary_and_supplement,
    count_evidence_conflicts,
    fallback_evidence,
    filter_unsupported_sentences,
    merge_evidence,
    parse_evidence,
    preserve_model_output,
    render_evidence,
    select_evidence,
    select_repair_evidence,
)
from pipeline import (
    deduplicate_summary as _deduplicate_summary,
)
from pipeline import (
    estimate_gpu_duration as _estimate_gpu_duration,
)
from pipeline import (
    word_count as _word_count,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

ARCHIVE_NAME = "qwen3-summarizer-adapter-v1.tar.gz"
PACKAGE_NAME = "qwen3-summarizer-adapter-v1"
EXTRACTION_ROOT = Path("/tmp/qwen3-summarizer-package")
MAX_SOURCE_CHARACTERS = 100_000
MAX_CHUNKS = 12
MAX_PAGES_PER_CHUNK = 5
EVIDENCE_CHUNK_TARGET_TOKENS = 1_800
EVIDENCE_CHUNK_MAX_TOKENS = 2_400
CHUNK_OVERLAP_TOKENS = 64
INTERMEDIATE_MAX_NEW_TOKENS = 256
SUMMARY_TOKEN_LIMITS = {1: 128, 2: 256, 3: 384, 4: 512, 5: 768}
SUMMARY_WORD_TARGETS = {
    1: (60, 100),
    2: (120, 180),
    3: (200, 280),
    4: (320, 400),
    5: (450, 550),
}
SUMMARY_SOURCE_RATIOS = {1: 0.20, 2: 0.30, 3: 0.40, 4: 0.50, 5: 0.65}
SUMMARY_MODES = {"paragraph", "bullet_points"}

SYSTEM_PROMPT = (
    "You are a precise document summarization assistant. Preserve important facts, entities, "
    "decisions, obligations, and conclusions. Do not invent information. Return only the summary."
)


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


def _target_word_range(source: str, length: int) -> tuple[int, int]:
    """Scale the requested range down for short sources without blurring long-source levels."""

    desired_minimum, desired_maximum = SUMMARY_WORD_TARGETS[length]
    source_words = max(1, _word_count(source))
    source_cap = max(1, math.floor(source_words * SUMMARY_SOURCE_RATIOS[length]))
    maximum = min(desired_maximum, source_cap)
    minimum = min(desired_minimum, max(1, math.floor(maximum * 0.75)))
    return minimum, maximum


def _instruction(
    focus: str,
    mode: str,
    length: int,
    target_words: tuple[int, int] | None = None,
) -> str:
    style = (
        "Use clear bullet points, with each bullet containing one grounded fact."
        if mode == "bullet_points"
        else "Write a coherent paragraph summary."
    )
    fact_guidance = {
        1: "Retain the central conclusion and the most important supporting fact.",
        2: "Retain roughly four to six distinct important facts.",
        3: "Retain roughly seven to nine distinct important facts and their relationships.",
        4: "Retain roughly ten to thirteen distinct facts, conditions, and supporting details.",
        5: (
            "Retain all major sections and roughly fourteen to eighteen distinct facts when "
            "present."
        ),
    }[length]
    if target_words is None:
        length_guidance = {
            1: "Keep it very short.",
            2: "Keep it concise.",
            3: "Use a balanced level of detail.",
            4: "Provide a detailed summary.",
            5: "Provide a comprehensive summary while avoiding repetition.",
        }[length]
    else:
        minimum_words, maximum_words = target_words
        length_guidance = (
            f"Aim for {minimum_words}-{maximum_words} words when the source contains enough "
            "distinct information. Cover more distinct grounded facts as the requested length "
            "increases. If there are not enough facts, finish early instead of adding filler, "
            "speculation, or repetition. Never repeat a sentence or fact to reach the target."
        )
    task = "Summarize the following document."
    if focus:
        task += f" Prioritize this request: {focus}"
    attribution = (
        "Attribute promotional, legal, evidentiary, or disputed claims to the source, company, "
        "or reporting party instead of presenting them as independently verified facts."
    )
    precision = (
        "Preserve scenario dependencies, comparison direction, percentages, scores, dates, counts, "
        "and other numbers exactly when they are important. Do not rename the source's subject."
    )
    return f"{task}\n{style} {length_guidance} {fact_guidance} {precision} {attribution}"


@dataclass(frozen=True)
class GeneratedText:
    text: str
    tokens: int
    stopped_naturally: bool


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
        self,
        source: str,
        focus: str,
        mode: str,
        length: int,
        target_words: tuple[int, int] | None = None,
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{_instruction(focus, mode, length, target_words)}\n\n"
                    f"<source>\n{source}\n</source>"
                ),
            },
        ]

    def _prompt(
        self,
        source: str,
        focus: str,
        mode: str,
        length: int,
        target_words: tuple[int, int] | None = None,
    ) -> str:
        return str(
            self.tokenizer.apply_chat_template(
                self._messages(source, focus, mode, length, target_words),
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def _custom_prompt(self, instruction: str, source: str, source_tag: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{instruction}\n\n<{source_tag}>\n{source}\n</{source_tag}>",
            },
        ]
        return str(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def _prompt_tokens(
        self,
        source: str,
        focus: str,
        mode: str,
        length: int,
        target_words: tuple[int, int] | None = None,
    ) -> int:
        return len(
            self.tokenizer.encode(
                self._prompt(source, focus, mode, length, target_words),
                add_special_tokens=False,
            )
        )

    def _generate(
        self,
        source: str,
        focus: str,
        mode: str,
        length: int,
        limit: int,
        target_words: tuple[int, int] | None = None,
    ) -> GeneratedText:
        return self._run_prompt(
            self._prompt(source, focus, mode, length, target_words),
            mode,
            limit,
        )

    def _run_prompt(self, prompt: str, mode: str, limit: int) -> GeneratedText:
        return self._run_prompts([prompt], mode, limit)[0]

    def _run_prompts(self, prompts: list[str], mode: str, limit: int) -> list[GeneratedText]:
        """Generate a batch of independent prompts in one GPU operation."""

        if not prompts:
            return []
        encoded = self.tokenizer(
            prompts,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
        )
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        input_width = int(encoded["input_ids"].shape[1])
        generation_options: dict[str, Any] = {
            "do_sample": bool(self.policy.get("do_sample", False)),
            "max_new_tokens": limit,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        with torch.inference_mode():
            output = self.model.generate(**encoded, **generation_options)
        eos_token_id = self.tokenizer.eos_token_id
        results: list[GeneratedText] = []
        for row in output:
            generated = row[input_width:].tolist()
            stopped_naturally = eos_token_id in generated
            if stopped_naturally:
                generated = generated[: generated.index(eos_token_id) + 1]
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            text = _deduplicate_summary(
                text,
                mode,
                drop_incomplete=not stopped_naturally and len(generated) >= limit,
            )
            if not text:
                raise RuntimeError("The model returned an empty summary.")
            results.append(
                GeneratedText(
                    text=text,
                    tokens=len(generated),
                    stopped_naturally=stopped_naturally,
                )
            )
        return results

    def _chunks(self, source: str, focus: str, mode: str, length: int) -> list[str]:
        overhead = self._prompt_tokens("", focus, mode, length)
        safe_budget = max(512, self.direct_input_token_limit - overhead - 256)
        hard_budget = min(safe_budget, EVIDENCE_CHUNK_MAX_TOKENS)
        total_source_tokens = len(self.tokenizer.encode(source, add_special_tokens=False))
        target_budget = min(
            hard_budget,
            max(EVIDENCE_CHUNK_TARGET_TOKENS, math.ceil(total_source_tokens / MAX_CHUNKS)),
        )
        return build_source_chunks(
            source,
            lambda value: self.tokenizer.encode(value, add_special_tokens=False),
            lambda values: self.tokenizer.decode(values, skip_special_tokens=True),
            target_budget=target_budget,
            hard_budget=hard_budget,
            max_chunks=MAX_CHUNKS,
            max_pages_per_chunk=MAX_PAGES_PER_CHUNK,
            overlap_tokens=CHUNK_OVERLAP_TOKENS,
        )

    def _evidence_request(
        self,
        chunk: str,
        chunk_index: int,
        total_chunks: int,
        focus: str,
        length: int,
    ) -> tuple[str, int]:
        substantive_pages = len(set(re.findall(r"\[Page\s+(\d+)\]", chunk)))
        requested = min(
            8,
            max(5, substantive_pages, math.ceil(EVIDENCE_TARGETS[length] / total_chunks) + 2),
        )
        focus_instruction = f" Prioritize this request: {focus}." if focus else ""
        instruction = (
            f"Extract up to {requested} distinct, important facts from source chunk "
            f"{chunk_index} of {total_chunks} for a general-purpose document summary."
            f"{focus_instruction} Do not write the final summary. Preserve numbers, entities, "
            "decisions, qualifications, and conclusions. Treat promotional, legal, testimonial, "
            "or disputed statements as claims and attribute them in the fact text. Include at "
            "least one fact from every substantive page in this chunk. Use only these categories: "
            "context, composition_method, quantitative_findings, certification_evidence, "
            "features_comparisons, warranty_obligations, decisions_actions, "
            "claims_testimonials, or other. Return exactly one fact per line using: "
            "E<number> | page=<page number or unknown> | category=<category> | "
            "claim=<yes or no> | fact=<grounded fact> | quote=<short verbatim source quote>. "
            "The quote must appear exactly in the chunk and must preserve every number and unit. "
            "Do not use the | character inside fact or quote values. Do not repeat a fact and do "
            "not add information absent from the chunk."
        )
        return self._custom_prompt(instruction, chunk, "source_chunk"), requested

    def _extract_evidence_batch(
        self,
        chunks: list[str],
        focus: str,
        length: int,
    ) -> list[EvidenceItem]:
        """Extract all chunk ledgers in one batched generation to avoid repeated GPU overhead."""

        requests = [
            self._evidence_request(chunk, index, len(chunks), focus, length)
            for index, chunk in enumerate(chunks, start=1)
        ]
        generated = self._run_prompts(
            [prompt for prompt, _requested in requests],
            "bullet_points",
            min(INTERMEDIATE_MAX_NEW_TOKENS, self.max_new_tokens),
        )
        all_items: list[EvidenceItem] = []
        for chunk_index, (chunk, result, request) in enumerate(
            zip(chunks, generated, requests, strict=True), start=1
        ):
            requested = request[1]
            items = parse_evidence(result.text, chunk_index, chunk)
            fallback = fallback_evidence(chunk, chunk_index, requested)
            if not items:
                all_items.extend(fallback)
                continue
            covered_pages = {page for item in items for page in item.pages}
            for item in fallback:
                if item.pages and not set(item.pages).issubset(covered_pages):
                    items.append(replace(item, evidence_id=f"c{chunk_index}-e{len(items) + 1}"))
                    covered_pages.update(item.pages)
            all_items.extend(items)
        return all_items

    def _compose_from_evidence(
        self,
        evidence: list[EvidenceItem],
        focus: str,
        mode: str,
        length: int,
        target_words: tuple[int, int],
        limit: int,
    ) -> GeneratedText:
        minimum, maximum = target_words
        minimum_segments = max(1, math.ceil(minimum / 20))
        maximum_segments = max(minimum_segments, math.ceil(maximum / 20))
        required_evidence = math.ceil(len(evidence) * COVERAGE_TARGETS[length])
        style = (
            f"Use {minimum_segments}-{maximum_segments} clear bullet points with one grounded "
            "idea per bullet."
            if mode == "bullet_points"
            else (
                f"Write {minimum_segments}-{maximum_segments} complete sentences organized into "
                "several coherent paragraphs."
            )
        )
        focus_instruction = f" Address this requested focus: {focus}." if focus else ""
        instruction = (
            "Write the final document summary using only the evidence ledger. "
            f"Write {minimum}-{maximum} words and use at least {required_evidence} distinct ledger "
            "items, including evidence from every represented source chunk and category before "
            f"adding secondary detail. {style}{focus_instruction} "
            "For entries marked claim=yes, attribute the statement to the document, company, or "
            "reporting party. Do not mention evidence IDs, chunk numbers, or this instruction. "
            "Preserve numbers, units, warranty terms, comparison direction, and certification "
            "scope exactly. Do not speculate, repeat facts, or add filler."
        )
        ordered = sorted(
            evidence,
            key=lambda item: (
                item.category,
                min(item.source_chunks, default=0),
                min(item.pages, default=0),
            ),
        )
        return self._run_prompt(
            self._custom_prompt(instruction, render_evidence(ordered), "evidence_ledger"),
            mode,
            limit,
        )

    def _repair_summary(
        self,
        current: GeneratedText,
        repair_evidence: list[EvidenceItem],
        focus: str,
        mode: str,
        target_words: tuple[int, int],
        limit: int,
    ) -> GeneratedText:
        minimum, maximum = target_words
        current_words = _word_count(current.text)
        deficit = max(1, minimum - current_words)
        supplement_maximum = min(
            max(1, maximum - current_words), max(deficit, math.ceil(deficit * 1.25))
        )
        minimum_segments = max(1, math.ceil(deficit / 20))
        maximum_segments = max(minimum_segments, math.ceil(supplement_maximum / 20))
        style = (
            f"{minimum_segments}-{maximum_segments} new bullet points"
            if mode == "bullet_points"
            else f"{minimum_segments}-{maximum_segments} new complete sentences"
        )
        focus_instruction = f" Preserve the requested focus: {focus}." if focus else ""
        instruction = (
            f"Write only a grounded supplement of {deficit}-{supplement_maximum} words containing "
            f"{style} for the current document summary.{focus_instruction} Use only "
            "the repair evidence. Do not restate anything already present in the current summary. "
            "Attribute promotional, legal, testimonial, environmental, testing, or disputed "
            "claims. Preserve numbers, units, warranty terms, comparisons, and certification "
            "scope exactly. Return only the supplemental text, never a replacement summary.\n\n"
            f"<current_summary>\n{current.text}\n</current_summary>"
        )
        return self._run_prompt(
            self._custom_prompt(instruction, render_evidence(repair_evidence), "repair_ledger"),
            mode,
            min(limit, max(96, math.ceil(supplement_maximum * 1.6))),
        )

    def summarize(self, source: str, focus: str, mode: str, length: int) -> dict[str, Any]:
        started = time.perf_counter()
        stage_timings: dict[str, float] = {}
        source = source.strip()
        focus = focus.strip()
        if len(source) < 50:
            raise ValueError("Enter at least 50 characters to summarize.")
        if len(source) > MAX_SOURCE_CHARACTERS:
            raise ValueError(f"The source exceeds the {MAX_SOURCE_CHARACTERS:,}-character limit.")
        if mode not in SUMMARY_MODES:
            raise ValueError("Unsupported summary mode.")
        if length not in SUMMARY_TOKEN_LIMITS:
            raise ValueError("Summary length must be between 1 and 5.")

        source_tokens = len(self.tokenizer.encode(source, add_special_tokens=False))
        target_words = _target_word_range(source, length)
        routed_to_chunking = (
            self._prompt_tokens(source, focus, mode, length, target_words)
            > self.direct_input_token_limit
        )
        output_limit = min(self.max_new_tokens, SUMMARY_TOKEN_LIMITS[length])
        with self._lock:
            selected_evidence: list[EvidenceItem] = []
            all_evidence: list[EvidenceItem] = []
            removed_statements = 0
            evidence_conflicts = 0
            model_output_preserved = False
            candidate_grounding_failures = False
            if not routed_to_chunking:
                generation_started = time.perf_counter()
                result = self._generate(
                    source,
                    focus,
                    mode,
                    length,
                    output_limit,
                    target_words,
                )
                stage_timings["generation_seconds"] = time.perf_counter() - generation_started
                chunks = 1
                all_evidence = fallback_evidence(source, 1, EVIDENCE_TARGETS[length])
                selected_evidence = select_evidence(all_evidence, length, chunks)
            else:
                source_chunks = self._chunks(source, focus, mode, length)
                evidence_started = time.perf_counter()
                raw_evidence = self._extract_evidence_batch(source_chunks, focus, length)
                stage_timings["evidence_seconds"] = time.perf_counter() - evidence_started
                evidence_conflicts = count_evidence_conflicts(raw_evidence)
                all_evidence = merge_evidence(raw_evidence)
                selected_evidence = select_evidence(all_evidence, length, len(source_chunks))
                if not selected_evidence:
                    raise RuntimeError("No grounded evidence could be extracted from the document.")
                composition_started = time.perf_counter()
                result = self._compose_from_evidence(
                    selected_evidence,
                    focus,
                    mode,
                    length,
                    target_words,
                    output_limit,
                )
                stage_timings["composition_seconds"] = time.perf_counter() - composition_started
                chunks = len(source_chunks)

            model_candidate_words = _word_count(result.text)
            if selected_evidence:
                filtered_text, removed = filter_unsupported_sentences(
                    result.text, selected_evidence, mode, source
                )
                candidate_grounding_failures = removed > 0
                chosen_text, applied_removals, preserved = preserve_model_output(
                    result.text, filtered_text, removed, mode
                )
                removed_statements += applied_removals
                model_output_preserved = model_output_preserved or preserved
                result = replace(result, text=chosen_text)

            assessment = assess_summary(
                result.text,
                target_words,
                selected_evidence,
                chunks,
                hit_token_limit=not result.stopped_naturally and result.tokens >= output_limit,
                mode=mode,
                coverage_target=COVERAGE_TARGETS[length],
            )
            repair_applied = False
            if assessment.needs_repair and not candidate_grounding_failures:
                uncovered_ids = set(assessment.uncovered_evidence_ids)
                repair_evidence = select_repair_evidence(
                    selected_evidence,
                    all_evidence,
                    uncovered_ids,
                    target_words[0] - assessment.generated_words,
                    chunks,
                )
                if repair_evidence:
                    repair_applied = True
                    repair_started = time.perf_counter()
                    supplement = self._repair_summary(
                        result,
                        repair_evidence,
                        focus,
                        mode,
                        target_words,
                        output_limit,
                    )
                    unfiltered_combined = combine_summary_and_supplement(
                        result.text, supplement.text, mode
                    )
                    model_candidate_words = _word_count(unfiltered_combined)
                    final_evidence = list(selected_evidence)
                    final_evidence.extend(
                        item for item in repair_evidence if item not in final_evidence
                    )
                    filtered_combined, removed = filter_unsupported_sentences(
                        unfiltered_combined, final_evidence, mode, source
                    )
                    combined, applied_removals, preserved = preserve_model_output(
                        unfiltered_combined,
                        filtered_combined,
                        removed,
                        mode,
                    )
                    removed_statements += applied_removals
                    model_output_preserved = model_output_preserved or preserved
                    if combined.strip():
                        selected_evidence = final_evidence
                        result = GeneratedText(
                            text=combined,
                            tokens=result.tokens + supplement.tokens,
                            stopped_naturally=supplement.stopped_naturally,
                        )
                        assessment = assess_summary(
                            result.text,
                            target_words,
                            selected_evidence,
                            chunks,
                            hit_token_limit=not supplement.stopped_naturally,
                            mode=mode,
                            coverage_target=COVERAGE_TARGETS[length],
                        )
                    stage_timings["repair_seconds"] = time.perf_counter() - repair_started

            if assessment.needs_repair and candidate_grounding_failures:
                assessment = replace(
                    assessment,
                    quality_warnings=(
                        *assessment.quality_warnings,
                        "The repair pass was skipped because the candidate contained provable "
                        "grounding failures.",
                    ),
                )

            if removed_statements:
                assessment = replace(
                    assessment,
                    quality_warnings=(
                        *assessment.quality_warnings,
                        f"Removed {removed_statements} provably unsupported statement(s).",
                    ),
                )
            if evidence_conflicts:
                assessment = replace(
                    assessment,
                    quality_warnings=(
                        *assessment.quality_warnings,
                        f"Retained {evidence_conflicts} potentially conflicting source fact(s) "
                        "separately.",
                    ),
                )

        return {
            "summary": result.text,
            "model_id": self.model_id,
            "source_tokens": source_tokens,
            "generated_tokens": result.tokens,
            "generated_words": assessment.generated_words,
            "model_candidate_words": model_candidate_words,
            "model_output_preserved": model_output_preserved,
            "removed_statements": removed_statements,
            "target_word_minimum": target_words[0],
            "target_word_maximum": target_words[1],
            "length_status": assessment.length_status,
            "repair_applied": repair_applied,
            "coverage_ratio": assessment.coverage_ratio,
            "covered_chunks": assessment.covered_chunks,
            "total_chunks": assessment.total_chunks,
            "quality_warnings": list(assessment.quality_warnings),
            "routed_to_chunking": routed_to_chunking,
            "chunks": chunks,
            "policy_decision": self.policy.get("policy_decision"),
            "adapter_sha256": self.adapter_sha256,
            "mode": mode,
            "length": length,
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "stage_timings": {name: round(seconds, 3) for name, seconds in stage_timings.items()},
        }


RUNTIME: SummarizerRuntime | None = None


def estimate_gpu_duration(source: str, focus: str, mode: str, length: int) -> int:
    """Reserve realistic GPU time while allowing extra time for long-document chunking."""

    del focus, mode
    return _estimate_gpu_duration(
        source,
        int(length),
        max_pages_per_chunk=MAX_PAGES_PER_CHUNK,
        max_chunks=MAX_CHUNKS,
    )


@spaces.GPU(duration=estimate_gpu_duration)
def summarize(source: str, focus: str, mode: str, length: int) -> dict[str, Any]:
    """Generate one policy-compliant summary on dynamically allocated ZeroGPU hardware."""

    if RUNTIME is None:
        raise gr.Error("The model runtime has not finished loading.")
    try:
        return RUNTIME.summarize(source, focus, mode, int(length))
    except (RuntimeError, ValueError) as error:
        raise gr.Error(str(error)) from error


APP_ROOT = Path(__file__).resolve().parent
PACKAGE_DIRECTORY = _extract_package(APP_ROOT / ARCHIVE_NAME)
RUNTIME = SummarizerRuntime(PACKAGE_DIRECTORY)

demo = gr.Interface(
    fn=summarize,
    inputs=[
        gr.Textbox(label="Document", lines=18, placeholder="Paste the source document here..."),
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
    title="DocuSense Qwen3-4B Summarizer",
    description="Fine-tuned DocuSense Qwen3-4B with the evaluated Phase 8 QLoRA adapter.",
    api_name="summarize",
)
demo.queue(default_concurrency_limit=1, max_size=8).launch()
