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
        domain: str,
        focus: str | None,
        mode: str = "paragraph",
        length: int = 3,
    ) -> RemoteSummary:
        assert text.startswith("A sufficiently long")
        assert domain == "long_report"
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


def test_summary_route_requires_remote_configuration() -> None:
    request = _request(Settings(app_env="test"))
    payload = SummaryRequest(text="A sufficiently long document for route validation." * 2)

    with pytest.raises(HTTPException) as error:
        summarize_text(payload, request)

    assert error.value.status_code == 503


def test_summary_route_returns_remote_result() -> None:
    request = _request(Settings(app_env="test"))
    request.app.state.summary_provider = FakeSummaryProvider()
    payload = SummaryRequest(
        text="A sufficiently long report for route validation." * 2,
        domain="long_report",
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


def test_gradio_rejects_a_second_local_request() -> None:
    client = GradioSpaceClient("https://example.invalid", token=None)
    assert client._request_slot.acquire(blocking=False)
    try:
        with pytest.raises(RemoteInferenceUnavailable, match="busy"):
            client.summarize("A" * 50, "general_article", None)
    finally:
        client._request_slot.release()
