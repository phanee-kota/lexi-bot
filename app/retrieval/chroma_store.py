from pathlib import Path

import chromadb

from app.config import settings


class ChromaStore:
    def __init__(self, directory: str | Path | None = None):
        path = Path(directory or settings.data_dir / "chroma")
        path.mkdir(parents=True, exist_ok=True)
        self.collection = chromadb.PersistentClient(path=str(path)).get_or_create_collection(
            settings.chroma_collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, documents: list[dict], embeddings: list[list[float]]) -> int:
        ids = [f"{doc['source']}:{doc['page']}:{i}" for i, doc in enumerate(documents)]
        self.collection.upsert(
            ids=ids,
            documents=[doc["text"] for doc in documents],
            metadatas=[{"source": doc["source"], "page": doc["page"]} for doc in documents],
            embeddings=embeddings,
        )
        return len(ids)

    def search(self, vector: list[float], k: int | None = None) -> list[dict]:
        if not (count := self.collection.count()):
            return []
        result = self.collection.query(query_embeddings=[vector], n_results=min(k or settings.retrieval_k, count))
        return [
            {"text": text, **metadata, "score": 1 - distance}
            for text, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]