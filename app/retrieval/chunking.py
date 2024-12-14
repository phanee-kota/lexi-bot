def chunk_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Split text on word boundaries with a small overlap."""
    words = text.split()
    step = max(1, size - overlap)
    return [" ".join(words[start : start + size]) for start in range(0, len(words), step)]


def chunk_pages(pages: list[dict], source: str, size: int = 700, overlap: int = 100) -> list[dict]:
    chunks = []
    for page in pages:
        chunks.extend(
            {"text": text, "source": source, "page": page["page"]}
            for text in chunk_text(page["text"], size, overlap)
        )
    return chunks
