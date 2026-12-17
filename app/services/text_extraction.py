"""Plain text extraction for supported upload types."""

import io
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.exceptions import InvalidDocumentError, UnsupportedFileTypeError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


def extract_text(filename: str, data: bytes) -> str:
    """Return the text of a .pdf or .txt file. Blocking: call via a worker thread."""
    extension = PurePath(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError("Only .pdf and .txt files are supported.")
    text = _extract_pdf(data) if extension == ".pdf" else _extract_txt(data)
    return text.replace("\x00", "").replace("\r\n", "\n").strip()


def _extract_txt(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace")


def _extract_pdf(data: bytes) -> str:
    if not data.lstrip().startswith(b"%PDF"):
        raise InvalidDocumentError("The file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise InvalidDocumentError("Encrypted PDFs are not supported.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except PyPdfError as exc:
        raise InvalidDocumentError("The PDF could not be read.") from exc
