from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.llm.generator import generate
from app.retrieval.reranker import rerank
from app.retrieval.service import retrieve


class RAGState(TypedDict, total=False):
    query: str
    passages: list[dict]
    answer: str


def retrieve_node(state: RAGState) -> RAGState:
    return {"passages": retrieve(state["query"])}


def rerank_node(state: RAGState) -> RAGState:
    return {"passages": rerank(state["query"], state["passages"])}


def generate_node(state: RAGState) -> RAGState:
    return {"answer": generate(state["query"], state["passages"])}


def build_workflow():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("generate", generate_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


workflow = build_workflow()
