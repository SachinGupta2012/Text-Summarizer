"""Bounded PDF extraction with page-aware selective OCR."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO

import pymupdf
import pytesseract  # type: ignore[import-untyped]
from PIL import Image
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pytesseract import TesseractError, TesseractNotFoundError

from summarizer_api.documents.models import DocumentProcessingError, ExtractionMethod
from summarizer_api.documents.normalization import normalize_text

_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z'\-]{1,}")
_CORRUPTION_PATTERN = re.compile(r"[�\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass(frozen=True)
class PageTextQuality:
    """Deterministic quality signals for one page of extracted text."""

    score: float
    usable: bool


@dataclass(frozen=True)
class PdfExtraction:
    """Page-aware PDF extraction result returned to the upload service."""

    text: str
    pages: int
    warnings: tuple[str, ...]
    extraction_method: ExtractionMethod
    ocr_pages: tuple[int, ...]


def _text_quality(text: str) -> PageTextQuality:
    normalized = normalize_text(text)
    if not normalized:
        return PageTextQuality(score=0.0, usable=False)

    characters = len(normalized)
    words = len(_WORD_PATTERN.findall(normalized))
    alpha_ratio = sum(character.isalpha() for character in normalized) / characters
    printable_ratio = sum(character.isprintable() for character in normalized) / characters
    corruption_ratio = len(_CORRUPTION_PATTERN.findall(normalized)) / characters
    score = (
        min(characters / 600, 1.0) * 0.30
        + min(words / 80, 1.0) * 0.30
        + min(alpha_ratio / 0.65, 1.0) * 0.20
        + printable_ratio * 0.20
        - min(corruption_ratio * 8, 0.50)
    )
    usable = (
        characters >= 80
        and words >= 12
        and alpha_ratio >= 0.35
        and printable_ratio >= 0.95
        and corruption_ratio <= 0.05
    )
    return PageTextQuality(score=max(0.0, score), usable=usable)


def _ocr_page(document: pymupdf.Document, page_index: int) -> str:
    """Render and OCR one page entirely in memory."""

    page = document.load_page(page_index)  # type: ignore[no-untyped-call]
    pixmap = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY, alpha=False)
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    try:
        return normalize_text(
            pytesseract.image_to_string(image, lang="eng", config="--oem 3 --psm 3")
        )
    finally:
        image.close()


def extract_pdf(content: bytes, max_pages: int) -> PdfExtraction:
    """Extract page text, replacing poor embedded OCR only when Tesseract is better."""

    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            raise DocumentProcessingError(
                422,
                "encrypted_pdf",
                "Encrypted or password-protected PDFs are not supported.",
            )
        pages = len(reader.pages)
        if pages > max_pages:
            raise DocumentProcessingError(
                422,
                "pdf_page_limit_exceeded",
                f"The PDF has {pages} pages; the limit is {max_pages}.",
            )
        native_pages = [normalize_text(page.extract_text() or "") for page in reader.pages]
    except DocumentProcessingError:
        raise
    except (PdfReadError, OSError, ValueError) as error:
        raise DocumentProcessingError(
            422, "malformed_pdf", "The PDF is malformed or cannot be read."
        ) from error

    selected_pages = list(native_pages)
    ocr_pages: list[int] = []
    low_confidence_pages: list[int] = []
    ocr_failed_pages: list[int] = []
    candidates = [
        index for index, text in enumerate(native_pages) if not _text_quality(text).usable
    ]

    if candidates:
        try:
            with pymupdf.open(  # type: ignore[no-untyped-call]
                stream=content, filetype="pdf"
            ) as document:
                for page_index in candidates:
                    try:
                        ocr_text = _ocr_page(document, page_index)
                    except (OSError, RuntimeError, TesseractError, TesseractNotFoundError):
                        ocr_failed_pages.append(page_index + 1)
                        continue
                    native_quality = _text_quality(native_pages[page_index])
                    ocr_quality = _text_quality(ocr_text)
                    if ocr_quality.score > native_quality.score and ocr_text:
                        selected_pages[page_index] = ocr_text
                        ocr_pages.append(page_index + 1)
                    if not _text_quality(selected_pages[page_index]).usable:
                        low_confidence_pages.append(page_index + 1)
        except (OSError, RuntimeError, ValueError):
            ocr_failed_pages.extend(index + 1 for index in candidates)

    page_blocks = [
        f"[Page {index}]\n{text}" for index, text in enumerate(selected_pages, start=1) if text
    ]
    text = normalize_text("\n\n".join(page_blocks))
    if len(text) < 50:
        raise DocumentProcessingError(
            422,
            "scanned_pdf_requires_ocr",
            "The PDF contains too little readable text after selective OCR.",
        )

    warnings: list[str] = []
    if ocr_pages:
        warnings.append(
            f"Selective OCR replaced low-quality embedded text on {len(ocr_pages)} page(s)."
        )
    if low_confidence_pages:
        warnings.append(
            "Low-confidence text remains on page(s): "
            + ", ".join(str(page) for page in sorted(set(low_confidence_pages)))
            + "."
        )
    if ocr_failed_pages:
        warnings.append(
            "OCR could not be completed for page(s): "
            + ", ".join(str(page) for page in sorted(set(ocr_failed_pages)))
            + "."
        )

    if len(ocr_pages) == pages:
        extraction_method: ExtractionMethod = "ocr"
    elif ocr_pages:
        extraction_method = "mixed_ocr"
    else:
        extraction_method = "native"
    return PdfExtraction(
        text=text,
        pages=pages,
        warnings=tuple(warnings),
        extraction_method=extraction_method,
        ocr_pages=tuple(ocr_pages),
    )
