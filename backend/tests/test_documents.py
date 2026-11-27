"""Secure document parsing and upload route tests."""

from io import BytesIO

import pytest
from docx import Document
from summarizer_api.documents import DocumentLimits, DocumentProcessingError, parse_document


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
