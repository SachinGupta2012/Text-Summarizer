"""Plain-text and Markdown extraction."""

from charset_normalizer import from_bytes

from summarizer_api.documents.models import DocumentProcessingError
from summarizer_api.documents.normalization import normalize_text


def extract_text(content: bytes) -> str:
    """Decode text conservatively while rejecting binary payloads."""

    if b"\x00" in content:
        raise DocumentProcessingError(415, "binary_text_file", "The uploaded text file is binary.")
    match = from_bytes(content).best()
    if match is None:
        raise DocumentProcessingError(
            422, "text_decode_failed", "The text encoding is unsupported."
        )
    return normalize_text(str(match))
