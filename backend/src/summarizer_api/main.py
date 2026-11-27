"""FastAPI application factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from summarizer_api.config import Settings, get_settings
from summarizer_api.inference import GradioSpaceClient
from summarizer_api.routes.health import router as health_router
from summarizer_api.routes.summaries import router as summaries_router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API application with explicit, testable configuration."""

    resolved_settings = settings or get_settings()
    application = FastAPI(
        title="Transformer Summarizer API",
        summary="Architecture foundation for the document summarization platform.",
        version=resolved_settings.app_version,
    )
    application.state.settings = resolved_settings
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[resolved_settings.frontend_origin],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )
    application.state.summary_provider = None
    if resolved_settings.hf_space_url is not None:
        token = (
            resolved_settings.hf_token.get_secret_value()
            if resolved_settings.hf_token is not None
            else None
        )
        application.state.summary_provider = GradioSpaceClient(
            str(resolved_settings.hf_space_url),
            token=token,
            api_name=resolved_settings.hf_space_api_name,
            timeout_seconds=resolved_settings.hf_space_timeout_seconds,
            expected_adapter_sha256=resolved_settings.hf_expected_adapter_sha256,
        )
    application.include_router(health_router)
    application.include_router(summaries_router)
    return application


app = create_app()
