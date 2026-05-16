from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.tools import rank_results, retrieve_local, search_legal_web
from app.config import settings
from app.llm.generator import generate
from app.retrieval.citations import citation_labels


class LegalState(TypedDict, total=False):
    query: str
    k: int
    route: str
    analysis: str
    plan: list[str]
    evidence: Annotated[list[dict], add]
    ranked_passages: list[dict]
    memory: list[str]
    answer: str
    citations: list[str]
    validation: str
    response: str


def meta_agent(state: LegalState) -> LegalState:
    topical_terms = ("latest", "current", "recent", "amendment", "notification")
    return {"route": "web_and_local" if any(term in state["query"].lower() for term in topical_terms) else "local"}


def query_analysis_agent(state: LegalState) -> LegalState:
    return {"analysis": f"Ground the answer in primary legal sources for: {state['query']}"}


def planner_agent(state: LegalState) -> LegalState:
    return {"plan": ["retrieve local authority", "add current sources if needed", "rerank evidence", "generate and validate"]}


def retriever_agent(state: LegalState) -> LegalState:
    return {"evidence": retrieve_local(state["query"], state.get("k", settings.retrieval_k))}


def web_search_agent(state: LegalState) -> LegalState:
    return {"evidence": search_legal_web(state["query"]) if state["route"] == "web_and_local" else []}


def memory_agent(state: LegalState) -> LegalState:
    return {"memory": [state["analysis"]]}


def ranking_agent(state: LegalState) -> LegalState:
    return {"ranked_passages": rank_results(state["query"], state.get("evidence", []), state.get("k", settings.rerank_k))}


def generator_agent(state: LegalState) -> LegalState:
    return {"answer": generate(state["query"], state.get("ranked_passages", []))}


def citation_agent(state: LegalState) -> LegalState:
    return {"citations": citation_labels(state.get("ranked_passages", []))}


def validator_agent(state: LegalState) -> LegalState:
    if not state.get("ranked_passages"):
        return {"validation": "No supporting sources were retrieved; this is not a legal conclusion."}
    return {"validation": "Grounded in retrieved sources. Verify primary authorities before relying on this answer."}


def final_response(state: LegalState) -> LegalState:
    sources = "\n".join(f"- {item}" for item in state.get("citations", [])) or "- No sources retrieved"
    return {"response": f"{state['answer']}\n\nSources:\n{sources}\n\n{state['validation']}"}


def build_workflow():
    graph = StateGraph(LegalState)
    for name, node in {
        "meta_agent": meta_agent, "query_analysis_agent": query_analysis_agent, "planner_agent": planner_agent,
        "retriever_agent": retriever_agent, "web_search_agent": web_search_agent, "memory_agent": memory_agent,
        "ranking_agent": ranking_agent, "generator_agent": generator_agent, "citation_agent": citation_agent,
        "validator_agent": validator_agent, "final_response": final_response,
    }.items():
        graph.add_node(name, node)
    graph.add_edge(START, "meta_agent")
    parallel_agents = ["query_analysis_agent", "planner_agent", "retriever_agent", "web_search_agent", "memory_agent"]
    graph.add_edge("meta_agent", parallel_agents)
    graph.add_edge(parallel_agents, "ranking_agent")
    graph.add_edge("ranking_agent", "generator_agent")
    graph.add_edge("generator_agent", "citation_agent")
    graph.add_edge("citation_agent", "validator_agent")
    graph.add_edge("validator_agent", "final_response")
    graph.add_edge("final_response", END)
    return graph.compile()


workflow = build_workflow()