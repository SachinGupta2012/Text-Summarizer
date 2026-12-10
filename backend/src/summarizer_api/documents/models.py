"""Types shared by document parsers."""

from dataclasses import dataclass
from typing import Literal

DocumentFormat = Literal["pdf", "docx", "txt", "md"]
ExtractionMethod = Literal["native", "mixed_ocr", "ocr"]


@dataclass(frozen=True)
class DocumentLimits:
    """Resource limits applied before extracted text reaches inference."""

    max_upload_bytes: int
    max_pdf_pages: int
    max_extracted_characters: int
    max_docx_expanded_bytes: int


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized text and safe metadata produced from an uploaded file."""

    text: str
    filename: str
    format: DocumentFormat
    pages: int | None
    characters: int
    warnings: tuple[str, ...] = ()
    extraction_method: ExtractionMethod | None = None
    ocr_pages: tuple[int, ...] = ()


class DocumentProcessingError(ValueError):
    """A stable client-facing parsing failure."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
