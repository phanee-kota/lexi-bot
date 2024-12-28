from sentence_transformers import SentenceTransformer

from app.config import settings


_model: SentenceTransformer | None = None


def embed(texts: list[str]) -> list[list[float]]:
    global _model
    _model = _model or SentenceTransformer(settings.embedding_model)
    return _model.encode(texts, normalize_embeddings=True).tolist()
