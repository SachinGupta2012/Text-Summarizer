"""Summary route and Gradio response contract tests."""

import pytest
from fastapi import HTTPException, Request
from summarizer_api.config import Settings
from summarizer_api.inference import (
    GradioSpaceClient,
    RemoteInferenceError,
    RemoteInferenceUnavailable,
    RemoteSummary,
)
from summarizer_api.main import create_app
from summarizer_api.routes.summaries import SummaryRequest, summarize_text


class FakeSummaryProvider:
    """Deterministic remote provider used by route tests."""

    def summarize(
        self,
        text: str,
        focus: str | None,
        mode: str = "paragraph",
        length: int = 3,
    ) -> RemoteSummary:
        assert text.startswith("A sufficiently long")
        assert focus == "decisions"
        assert mode == "bullet_points"
        assert length == 2
        return RemoteSummary(
            summary="The report records the final decisions.",
            model_id="Qwen/Qwen3-4B-Instruct-2507",
            source_tokens=128,
            generated_tokens=9,
            routed_to_chunking=False,
            chunks=1,
            policy_decision="extended_limit",
            mode=mode,
            length=length,
            generated_words=7,
            target_word_minimum=120,
            target_word_maximum=180,
            length_status="under_target",
            repair_applied=True,
            coverage_ratio=1.0,
            covered_chunks=1,
            total_chunks=1,
            quality_warnings=("The grounded summary remains under target.",),
        )


def _request(app_settings: Settings) -> Request:
    app = create_app(app_settings)
    return Request({"type": "http", "app": app})


def test_summary_route_is_registered() -> None:
    app = create_app(Settings(app_env="test"))
    assert "/v1/summaries" in {route.path for route in app.routes}
    assert "/v1/summaries/file" in {route.path for route in app.routes}


def test_frontend_origin_is_registered_for_cors() -> None:
    app = create_app(Settings(app_env="test", frontend_origin="https://summarizer.example.com"))
    middleware = next(item for item in app.user_middleware if item.cls.__name__ == "CORSMiddleware")

    assert middleware.kwargs["allow_origins"] == ["https://summarizer.example.com"]


def test_empty_remote_environment_values_are_unset() -> None:
    settings = Settings.model_validate(
        {"hf_space_url": "", "hf_token": "", "hf_expected_adapter_sha256": ""}
    )

    assert settings.hf_space_url is None
    assert settings.hf_token is None
    assert settings.hf_expected_adapter_sha256 is None


def test_default_adapter_identity_is_recovery_v2() -> None:
    settings = Settings(app_env="test")

    assert (
        settings.hf_expected_adapter_sha256
        == "652a7f78e55a8a4741bd1ad6e2310bcd4cb174d299b15f372d7ec84381f13b1b"
    )


def test_default_public_document_limits_fit_lambda_function_url() -> None:
    settings = Settings(app_env="test")

    assert settings.document_max_upload_mib == 4
    assert settings.document_max_pdf_pages == 10


def test_summary_route_requires_remote_configuration() -> None:
    request = _request(
        Settings(
            app_env="test",
            hf_space_url=None,
            hf_token=None,
            hf_expected_adapter_sha256=None,
        )
    )
    payload = SummaryRequest(text="A sufficiently long document for route validation." * 2)

    with pytest.raises(HTTPException) as error:
        summarize_text(payload, request)

    assert error.value.status_code == 503


def test_summary_route_returns_remote_result() -> None:
    request = _request(Settings(app_env="test"))
    request.app.state.summary_provider = FakeSummaryProvider()
    payload = SummaryRequest(
        text="A sufficiently long report for route validation." * 2,
        focus="decisions",
        mode="bullet_points",
        length=2,
    )

    response = summarize_text(payload, request)

    assert response.summary == "The report records the final decisions."
    assert response.model_id == "Qwen/Qwen3-4B-Instruct-2507"
    assert response.chunks == 1
    assert response.mode == "bullet_points"
    assert response.length == 2
    assert response.generated_words == 7
    assert response.target_word_minimum == 120
    assert response.target_word_maximum == 180
    assert response.length_status == "under_target"
    assert response.repair_applied is True
    assert response.coverage_ratio == 1.0
    assert response.quality_warnings
    assert response.document.source_type == "text"
    assert response.keywords


def test_gradio_complete_event_is_parsed() -> None:
    payload = GradioSpaceClient._complete_payload(
        'event: complete\ndata: [{"summary": "A result"}]\n'
    )

    assert payload == [{"summary": "A result"}]


def test_gradio_invalid_json_is_a_remote_error() -> None:
    with pytest.raises(RemoteInferenceError, match="invalid JSON"):
        GradioSpaceClient._complete_payload("event: complete\ndata: not-json\n")


def test_gradio_quota_error_is_retryable() -> None:
    event = (
        'event: error\ndata: {"title": "ZeroGPU quota exceeded", '
        '"error": "You have exceeded your free ZeroGPU quota"}\n'
    )

    with pytest.raises(RemoteInferenceUnavailable, match="quota resets"):
        GradioSpaceClient._complete_payload(event)


def test_gradio_illegal_duration_error_is_actionable_and_retryable() -> None:
    event = (
        'event: error\ndata: {"title": "ZeroGPU illegal duration", '
        '"error": "The requested GPU duration is larger than the maximum allowed."}\n'
    )

    with pytest.raises(RemoteInferenceUnavailable, match="duration-cap update"):
        GradioSpaceClient._complete_payload(event)


def test_gradio_rejects_a_different_adapter() -> None:
    client = GradioSpaceClient(
        "https://example.invalid",
        token=None,
        expected_adapter_sha256="a" * 64,
    )
    payload = [
        {
            "summary": "A valid summary.",
            "model_id": "Qwen/Qwen3-4B-Instruct-2507",
            "source_tokens": 100,
            "generated_tokens": 10,
            "routed_to_chunking": False,
            "chunks": 1,
            "policy_decision": "extended_limit",
            "adapter_sha256": "b" * 64,
            "mode": "paragraph",
            "length": 3,
        }
    ]

    with pytest.raises(RemoteInferenceError, match="unexpected adapter"):
        client._validate_summary(payload)


def test_gradio_accepts_word_target_metadata() -> None:
    client = GradioSpaceClient("https://example.invalid", token=None)
    payload = [
        {
            "summary": "A valid and sufficiently detailed summary.",
            "model_id": "Qwen/Qwen3-4B-Instruct-2507",
            "source_tokens": 1_000,
            "generated_tokens": 368,
            "generated_words": 331,
            "target_word_minimum": 320,
            "target_word_maximum": 400,
            "routed_to_chunking": False,
            "chunks": 1,
            "policy_decision": "extended_limit",
            "adapter_sha256": "a" * 64,
            "mode": "paragraph",
            "length": 4,
        }
    ]

    result = client._validate_summary(payload)

    assert result.generated_words == 331
    assert result.target_word_minimum == 320
    assert result.target_word_maximum == 400
    assert result.length_status is None


def test_gradio_accepts_complete_quality_metadata() -> None:
    client = GradioSpaceClient("https://example.invalid", token=None)
    payload = [
        {
            "summary": "A grounded summary covering both source chunks.",
            "model_id": "Qwen/Qwen3-4B-Instruct-2507",
            "source_tokens": 8_000,
            "generated_tokens": 500,
            "generated_words": 360,
            "target_word_minimum": 320,
            "target_word_maximum": 400,
            "length_status": "within_target",
            "repair_applied": True,
            "coverage_ratio": 0.875,
            "covered_chunks": 2,
            "total_chunks": 2,
            "quality_warnings": [],
            "runtime_seconds": 18.25,
            "stage_timings": {"generation_seconds": 17.8},
            "routed_to_chunking": True,
            "chunks": 2,
            "policy_decision": "extended_limit",
            "adapter_sha256": "a" * 64,
            "mode": "paragraph",
            "length": 4,
        }
    ]

    result = client._validate_summary(payload)

    assert result.length_status == "within_target"
    assert result.repair_applied is True
    assert result.coverage_ratio == 0.875
    assert result.covered_chunks == result.total_chunks == 2
    assert result.runtime_seconds == 18.25
    assert result.stage_timings == {"generation_seconds": 17.8}


def test_gradio_rejects_partial_quality_metadata() -> None:
    client = GradioSpaceClient("https://example.invalid", token=None)
    payload = [
        {
            "summary": "A summary.",
            "model_id": "Qwen/Qwen3-4B-Instruct-2507",
            "source_tokens": 100,
            "generated_tokens": 10,
            "routed_to_chunking": False,
            "chunks": 1,
            "policy_decision": "extended_limit",
            "adapter_sha256": "a" * 64,
            "mode": "paragraph",
            "length": 3,
            "length_status": "within_target",
        }
    ]

    with pytest.raises(RemoteInferenceError, match="incomplete quality metadata"):
        client._validate_summary(payload)


def test_gradio_rejects_a_second_local_request() -> None:
    client = GradioSpaceClient("https://example.invalid", token=None)
    assert client._request_slot.acquire(blocking=False)
    try:
        with pytest.raises(RemoteInferenceUnavailable, match="busy"):
            client.summarize("A" * 50, None)
    finally:
        client._request_slot.release()
