"""PDF text extraction with page and encryption gates."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from summarizer_api.documents.models import DocumentProcessingError
from summarizer_api.documents.normalization import normalize_text


def extract_pdf(content: bytes, max_pages: int) -> tuple[str, int, tuple[str, ...]]:
    """Extract page text and reject encrypted, malformed, or image-only PDFs."""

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
        empty_pages = 0
        extracted_pages: list[str] = []
        for page in reader.pages:
            page_text = normalize_text(page.extract_text() or "")
            if not page_text:
                empty_pages += 1
            extracted_pages.append(page_text)
    except DocumentProcessingError:
        raise
    except (PdfReadError, OSError, ValueError) as error:
        raise DocumentProcessingError(
            422, "malformed_pdf", "The PDF is malformed or cannot be read."
        ) from error

    text = normalize_text("\n\n".join(extracted_pages))
    if len(text) < 50:
        raise DocumentProcessingError(
            422,
            "scanned_pdf_requires_ocr",
            "The PDF contains too little extractable text and may require OCR.",
        )
    warnings = (f"{empty_pages} PDF page(s) contained no extractable text.",) if empty_pages else ()
    return text, pages, warnings
