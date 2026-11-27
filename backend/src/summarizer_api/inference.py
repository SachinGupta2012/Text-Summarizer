"""Client for the private Gradio Space inference endpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass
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
        domain: str,
        focus: str | None,
        mode: str = "paragraph",
        length: int = 3,
    ) -> RemoteSummary:
        if not self._request_slot.acquire(blocking=False):
            raise RemoteInferenceUnavailable(
                "The inference service is busy. Retry after the current summary finishes."
            )
        try:
            return self._summarize(text, domain, focus, mode, length)
        finally:
            self._request_slot.release()

    def _summarize(
        self,
        text: str,
        domain: str,
        focus: str | None,
        mode: str,
        length: int,
    ) -> RemoteSummary:
        endpoint = quote(self.api_name, safe="")
        submit_url = f"{self.base_url}/gradio_api/call/{endpoint}"
        request_body = json.dumps({"data": [text, domain, focus or "", mode, length]}).encode(
            "utf-8"
        )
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
        )
