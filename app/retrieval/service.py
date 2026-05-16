from pathlib import Path

from app.config import settings
from app.retrieval.chroma_store import ChromaStore
from app.retrieval.chunking import chunk_pages
from app.retrieval.embeddings import embed
from app.utils.pdf import extract_pdf_pages


def ingest_pdf(path: str | Path) -> int:
    document = Path(path)
    chunks = chunk_pages(extract_pdf_pages(document), document.name, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        return 0
    return ChromaStore().add(chunks, embed([chunk["text"] for chunk in chunks]))


def ingest_directory(path: str | Path) -> dict[str, int]:
    return {pdf.name: ingest_pdf(pdf) for pdf in sorted(Path(path).glob("*.pdf"))}


def retrieve(query: str, k: int | None = None) -> list[dict]:
    return ChromaStore().search(embed([query])[0], k)