from sentence_transformers import CrossEncoder

_model: CrossEncoder | None = None


def rerank(query: str, passages: list[dict], top_k: int = 3) -> list[dict]:
    """Rerank retrieved passages with a compact cross-encoder."""
    if not passages:
        return []
    global _model
    _model = _model or CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    scores = _model.predict([(query, item["text"]) for item in passages])
    ranked = [{**item, "rerank_score": float(score)} for item, score in zip(passages, scores)]
    return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)[:top_k]
