"""Format detection and bounded stateless document parsing."""

import re
from pathlib import Path

from summarizer_api.documents.docx import extract_docx
from summarizer_api.documents.models import (
    DocumentFormat,
    DocumentLimits,
    DocumentProcessingError,
    ExtractionMethod,
    ParsedDocument,
)
from summarizer_api.documents.pdf import extract_pdf
from summarizer_api.documents.text import extract_text

_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._ -]+")
_SUPPORTED_FORMATS: dict[str, DocumentFormat] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


def _safe_filename(filename: str | None) -> str:
    name = Path(filename or "document").name
    return _SAFE_FILENAME.sub("_", name).strip(" .") or "document"


def _detect_format(filename: str, content: bytes) -> DocumentFormat:
    extension = Path(filename).suffix.casefold()
    document_format = _SUPPORTED_FORMATS.get(extension)
    if document_format is None:
        raise DocumentProcessingError(
            415,
            "unsupported_document_type",
            "Supported file types are PDF, DOCX, TXT, and Markdown.",
        )
    if document_format == "pdf" and not content.startswith(b"%PDF-"):
        raise DocumentProcessingError(415, "file_signature_mismatch", "The file is not a PDF.")
    if document_format == "docx" and not content.startswith(b"PK"):
        raise DocumentProcessingError(415, "file_signature_mismatch", "The file is not a DOCX.")
    if document_format in {"txt", "md"} and (
        content.startswith(b"%PDF-") or content.startswith(b"PK")
    ):
        raise DocumentProcessingError(
            415, "file_signature_mismatch", "The file content does not match its extension."
        )
    return document_format


def parse_document(
    content: bytes,
    filename: str | None,
    content_type: str | None,
    limits: DocumentLimits,
) -> ParsedDocument:
    """Parse one bounded upload without persisting its bytes or extracted content."""

    del content_type  # Extension and file signatures are authoritative; browser MIME values vary.
    if not content:
        raise DocumentProcessingError(422, "empty_document", "The uploaded document is empty.")
    if len(content) > limits.max_upload_bytes:
        raise DocumentProcessingError(413, "upload_size_exceeded", "The upload is too large.")

    safe_filename = _safe_filename(filename)
    document_format = _detect_format(safe_filename, content)
    pages: int | None = None
    warnings: tuple[str, ...] = ()
    extraction_method: ExtractionMethod | None = None
    ocr_pages: tuple[int, ...] = ()
    if document_format == "pdf":
        extraction = extract_pdf(content, limits.max_pdf_pages)
        text = extraction.text
        pages = extraction.pages
        warnings = extraction.warnings
        extraction_method = extraction.extraction_method
        ocr_pages = extraction.ocr_pages
    elif document_format == "docx":
        text = extract_docx(content, limits.max_docx_expanded_bytes)
    else:
        text = extract_text(content)

    if len(text) < 50:
        raise DocumentProcessingError(
            422, "insufficient_document_text", "The document must contain at least 50 characters."
        )
    if len(text) > limits.max_extracted_characters:
        raise DocumentProcessingError(
            422,
            "extracted_text_limit_exceeded",
            "The extracted document text exceeds the processing limit.",
        )
    return ParsedDocument(
        text=text,
        filename=safe_filename,
        format=document_format,
        pages=pages,
        characters=len(text),
        warnings=warnings,
        extraction_method=extraction_method,
        ocr_pages=ocr_pages,
    )
