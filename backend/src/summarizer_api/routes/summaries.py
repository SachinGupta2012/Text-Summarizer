"""Stateless text and document summarization endpoints."""

from __future__ import annotations

import time
from functools import partial
from typing import Annotated, Literal, Protocol, cast

import anyio
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from summarizer_api.config import Settings
from summarizer_api.documents import (
    DocumentLimits,
    DocumentProcessingError,
    ParsedDocument,
    extract_keywords,
    parse_document,
)
from summarizer_api.inference import (
    RemoteInferenceError,
    RemoteInferenceUnavailable,
    RemoteSummary,
)

router = APIRouter(prefix="/v1", tags=["summaries"])

SummaryMode = Literal["paragraph", "bullet_points"]
SourceFormat = Literal["text", "pdf", "docx", "txt", "md"]


class SummaryRequest(BaseModel):
    """User-controlled text inputs accepted by the summarization service."""

    text: str = Field(min_length=50, max_length=100_000)
    focus: str | None = Field(default=None, max_length=2_000)
    mode: SummaryMode = "paragraph"
    length: int = Field(default=3, ge=1, le=5)


class DocumentMetadata(BaseModel):
    """Non-sensitive source metadata returned to the caller."""

    source_type: Literal["text", "file"]
    filename: str | None = None
    format: SourceFormat
    pages: int | None = None
    characters: int
    warnings: list[str] = Field(default_factory=list)
    extraction_method: Literal["native", "mixed_ocr", "ocr"] | None = None
    ocr_pages: list[int] = Field(default_factory=list)


class SummaryResponse(BaseModel):
    """Summary, controls, grounded keywords, and runtime metadata."""

    summary: str
    model_id: str
    source_tokens: int
    generated_tokens: int
    routed_to_chunking: bool
    chunks: int
    policy_decision: str | None
    mode: SummaryMode
    length: int = Field(ge=1, le=5)
    generated_words: int | None = Field(default=None, ge=1)
    target_word_minimum: int | None = Field(default=None, ge=1)
    target_word_maximum: int | None = Field(default=None, ge=1)
    length_status: Literal["within_target", "under_target", "over_target"] | None = None
    repair_applied: bool | None = None
    coverage_ratio: float | None = Field(default=None, ge=0, le=1)
    covered_chunks: int | None = Field(default=None, ge=0)
    total_chunks: int | None = Field(default=None, ge=1)
    quality_warnings: list[str] = Field(default_factory=list)
    runtime_seconds: float | None = Field(default=None, ge=0)
    stage_timings: dict[str, float] = Field(default_factory=dict)
    keywords: list[str]
    document: DocumentMetadata


class SummaryProvider(Protocol):
    """Remote inference behavior required by the HTTP routes."""

    def summarize(
        self,
        text: str,
        focus: str | None,
        mode: str = "paragraph",
        length: int = 3,
    ) -> RemoteSummary: ...


def _provider(request: Request) -> SummaryProvider:
    provider = cast(
        SummaryProvider | None,
        getattr(request.app.state, "summary_provider", None),
    )
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Remote inference is not configured.",
        )
    return provider


def _remote_summary(
    provider: SummaryProvider,
    text: str,
    focus: str | None,
    mode: SummaryMode,
    length: int,
) -> RemoteSummary:
    try:
        return provider.summarize(text, focus, mode, length)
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


def _response(
    result: RemoteSummary,
    text: str,
    metadata: DocumentMetadata,
    keyword_count: int,
    *,
    request_started: float,
    backend_timings: dict[str, float],
) -> SummaryResponse:
    keyword_started = time.perf_counter()
    keywords = list(extract_keywords(text, keyword_count))
    timings = dict(result.stage_timings)
    timings.update(backend_timings)
    timings["keyword_extraction_seconds"] = round(time.perf_counter() - keyword_started, 3)
    timings["backend_total_seconds"] = round(time.perf_counter() - request_started, 3)
    return SummaryResponse(
        **{**result.__dict__, "stage_timings": timings},
        keywords=keywords,
        document=metadata,
    )


def _limits(settings: Settings) -> DocumentLimits:
    return DocumentLimits(
        max_upload_bytes=settings.document_max_upload_mib * 1024 * 1024,
        max_pdf_pages=settings.document_max_pdf_pages,
        max_extracted_characters=settings.document_max_extracted_characters,
        max_docx_expanded_bytes=settings.document_max_docx_expanded_mib * 1024 * 1024,
    )


def _document_error(error: DocumentProcessingError) -> HTTPException:
    return HTTPException(
        status_code=error.status_code,
        detail={"code": error.code, "message": error.message},
    )


@router.post("/summaries", response_model=SummaryResponse)
def summarize_text(payload: SummaryRequest, request: Request) -> SummaryResponse:
    """Summarize pasted text without retaining the source after the request."""

    request_started = time.perf_counter()
    settings: Settings = request.app.state.settings
    inference_started = time.perf_counter()
    result = _remote_summary(
        _provider(request),
        payload.text,
        payload.focus,
        payload.mode,
        payload.length,
    )
    metadata = DocumentMetadata(
        source_type="text",
        format="text",
        characters=len(payload.text),
    )
    return _response(
        result,
        payload.text,
        metadata,
        settings.document_keyword_count,
        request_started=request_started,
        backend_timings={
            "remote_roundtrip_seconds": round(time.perf_counter() - inference_started, 3)
        },
    )


@router.post("/summaries/file", response_model=SummaryResponse)
async def summarize_file(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF, DOCX, TXT, or Markdown document")],
    focus: Annotated[str | None, Form(max_length=2_000)] = None,
    mode: Annotated[SummaryMode, Form()] = "paragraph",
    length: Annotated[int, Form(ge=1, le=5)] = 3,
) -> SummaryResponse:
    """Extract and summarize an uploaded document without persistent storage."""

    request_started = time.perf_counter()
    extraction_started = time.perf_counter()
    settings: Settings = request.app.state.settings
    max_upload_bytes = settings.document_max_upload_mib * 1024 * 1024
    try:
        content = await file.read(max_upload_bytes + 1)
        if len(content) > max_upload_bytes:
            raise DocumentProcessingError(413, "upload_size_exceeded", "The upload is too large.")
        with anyio.fail_after(settings.document_parse_timeout_seconds):
            parsed: ParsedDocument = await anyio.to_thread.run_sync(
                partial(
                    parse_document,
                    content,
                    file.filename,
                    file.content_type,
                    _limits(settings),
                ),
                abandon_on_cancel=True,
            )
    except DocumentProcessingError as error:
        raise _document_error(error) from error
    except TimeoutError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "document_parse_timeout",
                "message": "The document could not be parsed within the time limit.",
            },
        ) from error
    finally:
        await file.close()

    document_extraction_seconds = time.perf_counter() - extraction_started
    inference_started = time.perf_counter()
    result = await anyio.to_thread.run_sync(
        partial(
            _remote_summary,
            _provider(request),
            parsed.text,
            focus,
            mode,
            length,
        )
    )
    metadata = DocumentMetadata(
        source_type="file",
        filename=parsed.filename,
        format=parsed.format,
        pages=parsed.pages,
        characters=parsed.characters,
        warnings=list(parsed.warnings),
        extraction_method=parsed.extraction_method,
        ocr_pages=list(parsed.ocr_pages),
    )
    return _response(
        result,
        parsed.text,
        metadata,
        settings.document_keyword_count,
        request_started=request_started,
        backend_timings={
            "document_extraction_seconds": round(document_extraction_seconds, 3),
            "remote_roundtrip_seconds": round(time.perf_counter() - inference_started, 3),
        },
    )
