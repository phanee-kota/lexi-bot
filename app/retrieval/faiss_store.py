import json
from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.index_path = self.directory / "index.faiss"
        self.docs_path = self.directory / "documents.json"

    def save(self, vectors: list[list[float]], documents: list[dict]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        index = faiss.IndexFlatIP(len(vectors[0]))
        index.add(np.asarray(vectors, dtype="float32"))
        faiss.write_index(index, str(self.index_path))
        self.docs_path.write_text(json.dumps(documents), encoding="utf-8")

    def search(self, vector: list[float], k: int = 5) -> list[dict]:
        index = faiss.read_index(str(self.index_path))
        documents = json.loads(self.docs_path.read_text(encoding="utf-8"))
        scores, ids = index.search(np.asarray([vector], dtype="float32"), k)
        return [{**documents[i], "score": float(score)} for score, i in zip(scores[0], ids[0]) if i >= 0]
