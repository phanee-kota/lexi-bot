import os

from app.retrieval.reranker import rerank
from app.retrieval.service import retrieve


def search_legal_web(query: str, limit: int = 3) -> list[dict]:
    """Search the web when Tavily credentials are available; otherwise return no results."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []
    from tavily import TavilyClient

    results = TavilyClient(api_key=api_key).search(query=query, max_results=limit)["results"]
    return [
        {"text": item["content"], "source": item["url"], "page": 0, "score": item.get("score", 0.0)}
        for item in results
    ]


def retrieve_local(query: str) -> list[dict]:
    return retrieve(query)


def rank_results(query: str, passages: list[dict]) -> list[dict]:
    return rerank(query, passages)
