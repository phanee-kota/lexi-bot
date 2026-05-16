from sentence_transformers import CrossEncoder

from app.config import settings

_model: CrossEncoder | None = None


def rerank(query: str, passages: list[dict], top_k: int | None = None) -> list[dict]:
    """Rerank evidence while preserving source metadata."""
    if not passages:
        return []
    global _model
    _model = _model or CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    scores = _model.predict([(query, item["text"]) for item in passages])
    ranked = [{**item, "rerank_score": float(score)} for item, score in zip(passages, scores)]
    return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)[: top_k or settings.rerank_k]