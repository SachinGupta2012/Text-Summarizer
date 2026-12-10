"""Client for the private Gradio Space inference endpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from threading import BoundedSemaphore
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


class RemoteInferenceError(RuntimeError):
    """The remote model endpoint failed or returned an invalid response."""


class RemoteInferenceUnavailable(RemoteInferenceError):
    """The remote model endpoint could not be reached."""


@dataclass(frozen=True)
class RemoteSummary:
    """Validated summary returned by the Gradio Space."""

    summary: str
    model_id: str
    source_tokens: int
    generated_tokens: int
    routed_to_chunking: bool
    chunks: int
    policy_decision: str | None
    mode: str
    length: int
    generated_words: int | None = None
    target_word_minimum: int | None = None
    target_word_maximum: int | None = None
    length_status: str | None = None
    repair_applied: bool | None = None
    coverage_ratio: float | None = None
    covered_chunks: int | None = None
    total_chunks: int | None = None
    quality_warnings: tuple[str, ...] = ()
    runtime_seconds: float | None = None
    stage_timings: dict[str, float] = field(default_factory=dict)


class GradioSpaceClient:
    """Minimal Gradio queue client that keeps the Hugging Face token server-side."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None,
        api_name: str = "summarize",
        timeout_seconds: float = 300,
        expected_adapter_sha256: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.api_name = api_name.removeprefix("/")
        self.timeout_seconds = timeout_seconds
        self.expected_adapter_sha256 = expected_adapter_sha256
        self._request_slot = BoundedSemaphore(value=1)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _read(self, request: Request) -> str:
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return bytes(response.read()).decode("utf-8")
        except HTTPError as error:
            if error.code in {408, 425, 429} or error.code >= 500:
                raise RemoteInferenceUnavailable(
                    f"The inference Space is temporarily unavailable (HTTP {error.code})."
                ) from error
            raise RemoteInferenceError(
                f"The inference Space returned HTTP {error.code}."
            ) from error
        except (TimeoutError, URLError) as error:
            raise RemoteInferenceUnavailable("The inference Space is unavailable.") from error

    def summarize(
        self,
        text: str,
        focus: str | None,
        mode: str = "paragraph",
        length: int = 3,
    ) -> RemoteSummary:
        if not self._request_slot.acquire(blocking=False):
            raise RemoteInferenceUnavailable(
                "The inference service is busy. Retry after the current summary finishes."
            )
        try:
            return self._summarize(text, focus, mode, length)
        finally:
            self._request_slot.release()

    def _summarize(
        self,
        text: str,
        focus: str | None,
        mode: str,
        length: int,
    ) -> RemoteSummary:
        endpoint = quote(self.api_name, safe="")
        submit_url = f"{self.base_url}/gradio_api/call/{endpoint}"
        request_body = json.dumps({"data": [text, focus or "", mode, length]}).encode("utf-8")
        submit = Request(
            submit_url,
            data=request_body,
            headers=self._headers(),
            method="POST",
        )
        submitted = self._decode_json(self._read(submit))
        event_id = submitted.get("event_id") if isinstance(submitted, dict) else None
        if not isinstance(event_id, str) or not event_id:
            raise RemoteInferenceError("The inference Space did not return a job identifier.")

        result_request = Request(
            f"{submit_url}/{quote(event_id, safe='')}",
            headers=self._headers(),
            method="GET",
        )
        payload = self._complete_payload(self._read(result_request))
        return self._validate_summary(payload)

    @staticmethod
    def _decode_json(value: str) -> Any:
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError) as error:
            raise RemoteInferenceError("The inference Space returned invalid JSON.") from error

    @staticmethod
    def _complete_payload(events: str) -> Any:
        current_event: str | None = None
        for line in events.splitlines():
            if line.startswith("event:"):
                current_event = line.partition(":")[2].strip()
            elif line.startswith("data:") and current_event == "complete":
                return GradioSpaceClient._decode_json(line.partition(":")[2].strip())
            elif line.startswith("data:") and current_event == "error":
                error_payload = GradioSpaceClient._decode_json(line.partition(":")[2].strip())
                if isinstance(error_payload, dict):
                    title = error_payload.get("title")
                    message = error_payload.get("error")
                    if title == "ZeroGPU quota exceeded" or (
                        isinstance(message, str) and "ZeroGPU quota" in message
                    ):
                        raise RemoteInferenceUnavailable(
                            "The inference Space has insufficient ZeroGPU quota. Retry after its "
                            "quota resets."
                        )
                    if title == "ZeroGPU illegal duration" or (
                        isinstance(message, str)
                        and "GPU duration" in message
                        and "maximum allowed" in message
                    ):
                        raise RemoteInferenceUnavailable(
                            "The inference Space rejected the requested GPU duration. Deploy the "
                            "free-tier duration-cap update and retry."
                        )
                raise RemoteInferenceError("The inference Space failed while generating a summary.")
        raise RemoteInferenceError("The inference Space returned no completed result.")

    def _validate_summary(self, payload: Any) -> RemoteSummary:
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise RemoteInferenceError("The inference Space returned an unexpected result shape.")
        value = payload[0]
        required = {
            "summary": str,
            "model_id": str,
            "source_tokens": int,
            "generated_tokens": int,
            "routed_to_chunking": bool,
            "chunks": int,
        }
        if any(type(value.get(key)) is not expected for key, expected in required.items()):
            raise RemoteInferenceError("The inference Space returned invalid summary metadata.")
        policy = value.get("policy_decision")
        if policy is not None and not isinstance(policy, str):
            raise RemoteInferenceError("The inference Space returned an invalid policy decision.")
        mode = value.get("mode")
        length = value.get("length")
        if mode not in {"paragraph", "bullet_points"} or type(length) is not int:
            raise RemoteInferenceError("The inference Space returned invalid output controls.")
        if not 1 <= length <= 5:
            raise RemoteInferenceError("The inference Space returned an invalid summary length.")
        generated_words = value.get("generated_words")
        target_word_minimum = value.get("target_word_minimum")
        target_word_maximum = value.get("target_word_maximum")
        word_metadata = (generated_words, target_word_minimum, target_word_maximum)
        if any(item is not None and type(item) is not int for item in word_metadata):
            raise RemoteInferenceError("The inference Space returned invalid word metadata.")
        if generated_words is not None and generated_words < 1:
            raise RemoteInferenceError(
                "The inference Space returned an invalid generated word count."
            )
        if (target_word_minimum is None) != (target_word_maximum is None):
            raise RemoteInferenceError("The inference Space returned an incomplete word target.")
        if (
            target_word_minimum is not None
            and target_word_maximum is not None
            and (target_word_minimum < 1 or target_word_maximum < target_word_minimum)
        ):
            raise RemoteInferenceError("The inference Space returned an invalid word target.")
        length_status = value.get("length_status")
        repair_applied = value.get("repair_applied")
        coverage_ratio = value.get("coverage_ratio")
        covered_chunks = value.get("covered_chunks")
        total_chunks = value.get("total_chunks")
        quality_warnings = value.get("quality_warnings")
        runtime_seconds = value.get("runtime_seconds")
        stage_timings = value.get("stage_timings")
        quality_values = (
            length_status,
            repair_applied,
            coverage_ratio,
            covered_chunks,
            total_chunks,
            quality_warnings,
        )
        quality_present = [item is not None for item in quality_values]
        if any(quality_present) and not all(quality_present):
            raise RemoteInferenceError("The inference Space returned incomplete quality metadata.")
        if all(quality_present):
            if length_status not in {"within_target", "under_target", "over_target"}:
                raise RemoteInferenceError("The inference Space returned an invalid length status.")
            if type(repair_applied) is not bool:
                raise RemoteInferenceError("The inference Space returned an invalid repair status.")
            if (
                isinstance(coverage_ratio, bool)
                or not isinstance(coverage_ratio, (int, float))
                or not 0 <= float(coverage_ratio) <= 1
            ):
                raise RemoteInferenceError(
                    "The inference Space returned invalid coverage metadata."
                )
            if (
                type(covered_chunks) is not int
                or type(total_chunks) is not int
                or covered_chunks < 0
                or total_chunks < 1
                or covered_chunks > total_chunks
                or total_chunks != value["chunks"]
            ):
                raise RemoteInferenceError("The inference Space returned invalid chunk coverage.")
            if not isinstance(quality_warnings, list) or not all(
                isinstance(item, str) for item in quality_warnings
            ):
                raise RemoteInferenceError("The inference Space returned invalid quality warnings.")
        if runtime_seconds is not None and (
            isinstance(runtime_seconds, bool)
            or not isinstance(runtime_seconds, (int, float))
            or runtime_seconds < 0
        ):
            raise RemoteInferenceError("The inference Space returned an invalid runtime.")
        if stage_timings is not None and (
            not isinstance(stage_timings, dict)
            or not all(
                isinstance(name, str)
                and not isinstance(seconds, bool)
                and isinstance(seconds, (int, float))
                and seconds >= 0
                for name, seconds in stage_timings.items()
            )
        ):
            raise RemoteInferenceError("The inference Space returned invalid stage timings.")
        adapter_sha256 = value.get("adapter_sha256")
        if not isinstance(adapter_sha256, str):
            raise RemoteInferenceError("The inference Space returned no adapter identity.")
        if (
            self.expected_adapter_sha256 is not None
            and adapter_sha256 != self.expected_adapter_sha256
        ):
            raise RemoteInferenceError("The inference Space returned an unexpected adapter.")
        if not value["summary"].strip() or not value["model_id"].strip():
            raise RemoteInferenceError("The inference Space returned an empty summary identity.")
        if value["source_tokens"] < 1 or value["generated_tokens"] < 1 or value["chunks"] < 1:
            raise RemoteInferenceError("The inference Space returned invalid token metadata.")
        return RemoteSummary(
            summary=value["summary"],
            model_id=value["model_id"],
            source_tokens=value["source_tokens"],
            generated_tokens=value["generated_tokens"],
            routed_to_chunking=value["routed_to_chunking"],
            chunks=value["chunks"],
            policy_decision=policy,
            mode=mode,
            length=length,
            generated_words=generated_words,
            target_word_minimum=target_word_minimum,
            target_word_maximum=target_word_maximum,
            length_status=length_status,
            repair_applied=repair_applied,
            coverage_ratio=(float(coverage_ratio) if coverage_ratio is not None else None),
            covered_chunks=covered_chunks,
            total_chunks=total_chunks,
            quality_warnings=tuple(quality_warnings or ()),
            runtime_seconds=(float(runtime_seconds) if runtime_seconds is not None else None),
            stage_timings={
                str(name): float(seconds) for name, seconds in (stage_timings or {}).items()
            },
        )
