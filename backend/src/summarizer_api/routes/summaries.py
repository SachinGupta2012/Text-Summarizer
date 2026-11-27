"""Document summarization endpoint backed by the private ZeroGPU Space."""

from __future__ import annotations

from typing import Literal, Protocol, cast

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from summarizer_api.inference import (
    RemoteInferenceError,
    RemoteInferenceUnavailable,
    RemoteSummary,
)

router = APIRouter(prefix="/v1", tags=["summaries"])

DocumentDomain = Literal[
    "general_article",
    "long_report",
    "legal_document",
    "meeting",
    "customer_support",
]


class SummaryRequest(BaseModel):
    """User-controlled inputs accepted by the summarization service."""

    text: str = Field(min_length=50, max_length=100_000)
    domain: DocumentDomain = "general_article"
    focus: str | None = Field(default=None, max_length=2_000)


class SummaryResponse(BaseModel):
    """Summary and reference-free runtime metadata."""

    summary: str
    model_id: str
    source_tokens: int
    generated_tokens: int
    routed_to_chunking: bool
    chunks: int
    policy_decision: str | None


class SummaryProvider(Protocol):
    """Remote inference behavior required by the HTTP route."""

    def summarize(self, text: str, domain: str, focus: str | None) -> RemoteSummary: ...


@router.post("/summaries", response_model=SummaryResponse)
def summarize_document(payload: SummaryRequest, request: Request) -> SummaryResponse:
    """Generate a summary without exposing the Hugging Face token to the browser."""

    provider = cast(
        SummaryProvider | None,
        getattr(request.app.state, "summary_provider", None),
    )
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Remote inference is not configured.",
        )
    try:
        result = provider.summarize(payload.text, payload.domain, payload.focus)
    except RemoteInferenceUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except RemoteInferenceError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error
    return SummaryResponse(**result.__dict__)
