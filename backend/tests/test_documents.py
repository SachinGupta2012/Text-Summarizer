"""Secure document parsing and upload route tests."""

from io import BytesIO

import pymupdf
import pytest
from docx import Document
from summarizer_api.documents import DocumentLimits, DocumentProcessingError, parse_document
from summarizer_api.documents import pdf as pdf_module


def _limits(**overrides: int) -> DocumentLimits:
    values = {
        "max_upload_bytes": 1024 * 1024,
        "max_pdf_pages": 10,
        "max_extracted_characters": 100_000,
        "max_docx_expanded_bytes": 5 * 1024 * 1024,
    }
    values.update(overrides)
    return DocumentLimits(**values)


def _docx_bytes() -> bytes:
    document = Document()
    document.add_heading("Quarterly planning", level=1)
    document.add_paragraph(
        "The team approved the launch plan and assigned the final review to Priya for Friday."
    )
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Budget"
    table.cell(0, 1).text = "$12,000"
    target = BytesIO()
    document.save(target)
    return target.getvalue()


def _pdf_bytes(*pages: str) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(
                pymupdf.Rect(50, 50, 545, 790),
                text,
                fontsize=11,
            )
    content = document.tobytes()
    document.close()
    return content


def test_plain_text_is_normalized_without_persistence() -> None:
    parsed = parse_document(
        b"A project update with enough useful text for the summarizer.\r\n\r\nNext step.  ",
        "update.txt",
        "text/plain",
        _limits(),
    )

    assert parsed.format == "txt"
    assert "\r" not in parsed.text
    assert parsed.characters == len(parsed.text)


def test_docx_parses_paragraphs_and_tables() -> None:
    parsed = parse_document(
        _docx_bytes(),
        "planning.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _limits(),
    )

    assert parsed.format == "docx"
    assert "Quarterly planning" in parsed.text
    assert "Budget | $12,000" in parsed.text


def test_searchable_pdf_preserves_page_markers_without_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_ocr(document: pymupdf.Document, page_index: int) -> str:
        raise AssertionError(f"OCR should not run for clean page {page_index}")

    monkeypatch.setattr(pdf_module, "_ocr_page", unexpected_ocr)
    content = _pdf_bytes(
        "Quarterly report. The council approved twenty electric buses and three new routes. "
        "Implementation begins in January and progress reports will be published quarterly."
    )

    parsed = parse_document(content, "report.pdf", "application/pdf", _limits())

    assert parsed.extraction_method == "native"
    assert parsed.ocr_pages == ()
    assert parsed.text.startswith("[Page 1]")


def test_image_only_pdf_uses_in_memory_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pdf_module,
        "_ocr_page",
        lambda document, page_index: (
            "Scanned project report with enough readable text. The council approved the plan, "
            "assigned a twelve million dollar budget, and scheduled quarterly progress reports."
        ),
    )

    parsed = parse_document(_pdf_bytes(""), "scan.pdf", "application/pdf", _limits())

    assert parsed.extraction_method == "ocr"
    assert parsed.ocr_pages == (1,)
    assert "Selective OCR" in " ".join(parsed.warnings)


def test_mixed_pdf_uses_ocr_only_for_low_quality_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pdf_module,
        "_ocr_page",
        lambda document, page_index: (
            "Second scanned page containing warranty terms, product comparisons, test results, "
            "and a detailed buyer guide for density and firmness measurements."
        ),
    )
    content = _pdf_bytes(
        "First searchable page containing company background, material descriptions, testing "
        "claims, certifications, and enough readable words to pass the native quality gate.",
        "",
    )

    parsed = parse_document(content, "mixed.pdf", "application/pdf", _limits())

    assert parsed.extraction_method == "mixed_ocr"
    assert parsed.ocr_pages == (2,)
    assert "[Page 1]" in parsed.text and "[Page 2]" in parsed.text


def test_signature_mismatch_is_rejected() -> None:
    with pytest.raises(DocumentProcessingError) as error:
        parse_document(b"This is not really a PDF." * 3, "report.pdf", "application/pdf", _limits())

    assert error.value.status_code == 415
    assert error.value.code == "file_signature_mismatch"


def test_upload_size_limit_is_rejected() -> None:
    with pytest.raises(DocumentProcessingError) as error:
        parse_document(b"A" * 101, "large.txt", "text/plain", _limits(max_upload_bytes=100))

    assert error.value.status_code == 413
    assert error.value.code == "upload_size_exceeded"
