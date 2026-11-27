"""DOCX extraction and decompression-bomb protection."""

from io import BytesIO
from zipfile import BadZipFile, ZipFile

from docx import Document

from summarizer_api.documents.models import DocumentProcessingError
from summarizer_api.documents.normalization import normalize_text


def _validate_archive(content: bytes, max_expanded_bytes: int) -> None:
    try:
        with ZipFile(BytesIO(content)) as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise DocumentProcessingError(
                    415, "invalid_docx", "The uploaded ZIP file is not a DOCX document."
                )
            expanded_bytes = sum(item.file_size for item in archive.infolist())
            if expanded_bytes > max_expanded_bytes:
                raise DocumentProcessingError(
                    413,
                    "docx_expanded_size_exceeded",
                    "The expanded DOCX content exceeds the safety limit.",
                )
            if any(item.flag_bits & 0x1 for item in archive.infolist()):
                raise DocumentProcessingError(
                    422, "encrypted_docx", "Encrypted DOCX files are not supported."
                )
    except DocumentProcessingError:
        raise
    except BadZipFile as error:
        raise DocumentProcessingError(
            422, "malformed_docx", "The DOCX file is malformed."
        ) from error


def extract_docx(content: bytes, max_expanded_bytes: int) -> str:
    """Extract paragraphs, list items, and table cells in document order groups."""

    _validate_archive(content, max_expanded_bytes)
    try:
        document = Document(BytesIO(content))
        sections = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [normalize_text(cell.text) for cell in row.cells]
                row_text = " | ".join(cell for cell in cells if cell)
                if row_text:
                    sections.append(row_text)
    except (BadZipFile, KeyError, ValueError) as error:
        raise DocumentProcessingError(
            422, "malformed_docx", "The DOCX file is malformed."
        ) from error
    return normalize_text("\n\n".join(sections))
