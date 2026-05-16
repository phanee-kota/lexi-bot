import os

from app.config import settings
from app.retrieval.reranker import rerank
from app.retrieval.service import retrieve


def search_legal_web(query: str, limit: int = 3) -> list[dict]:
    api_key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []
    from tavily import TavilyClient

    results = TavilyClient(api_key=api_key).search(query=query, max_results=limit, search_depth="basic")["results"]
    return [
        {"text": item["content"], "source": item["url"], "page": 0, "score": item.get("score", 0.0)}
        for item in results
        if item.get("content")
    ]


def retrieve_local(query: str, k: int) -> list[dict]:
    return retrieve(query, k)


def rank_results(query: str, passages: list[dict], k: int) -> list[dict]:
    return rerank(query, passages, k)