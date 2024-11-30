from pathlib import Path

from pypdf import PdfReader


def extract_pdf_pages(path: str | Path) -> list[dict]:
    """Return non-empty page text with one-based page numbers."""
    reader = PdfReader(str(path))
    return [
        {"text": text.strip(), "page": number}
        for number, page in enumerate(reader.pages, start=1)
        if (text := page.extract_text()) and text.strip()
    ]
