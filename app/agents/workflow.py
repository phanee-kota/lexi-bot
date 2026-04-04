from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.tools import rank_results, retrieve_local, search_legal_web
from app.llm.generator import generate
from app.retrieval.citations import citation_labels


class LegalState(TypedDict, total=False):
    query: str
    route: str
    analysis: str
    plan: list[str]
    passages: Annotated[list[dict], add]
    memory: list[str]
    answer: str
    citations: list[str]
    validation: str
    response: str


def meta_agent(state: LegalState) -> LegalState:
    query = state["query"].lower()
    route = "web_and_local" if any(word in query for word in ("latest", "current", "recent")) else "local"
    return {"route": route}


def query_analysis_agent(state: LegalState) -> LegalState:
    return {"analysis": "Legal research question requiring grounded sources."}


def planner_agent(state: LegalState) -> LegalState:
    return {"plan": ["retrieve evidence", "rank evidence", "draft grounded answer", "validate citations"]}


def retriever_agent(state: LegalState) -> LegalState:
    return {"passages": retrieve_local(state["query"])}


def web_search_agent(state: LegalState) -> LegalState:
    results = search_legal_web(state["query"]) if state["route"] == "web_and_local" else []
    return {"passages": results}


def memory_agent(state: LegalState) -> LegalState:
    return {"memory": [state["analysis"]]}


def ranking_agent(state: LegalState) -> LegalState:
    return {"passages": rank_results(state["query"], state.get("passages", []))}


def generator_agent(state: LegalState) -> LegalState:
    return {"answer": generate(state["query"], state.get("passages", []))}


def citation_agent(state: LegalState) -> LegalState:
    return {"citations": citation_labels(state.get("passages", []))}


def validator_agent(state: LegalState) -> LegalState:
    if not state.get("passages"):
        return {"validation": "No supporting sources were retrieved."}
    return {"validation": "Sources were retrieved; verify primary authorities before relying on this answer."}


def final_response(state: LegalState) -> LegalState:
    citations = "\n".join(f"- {citation}" for citation in state.get("citations", [])) or "- No sources retrieved"
    response = f"{state['answer']}\n\nSources:\n{citations}\n\n{state['validation']}"
    return {"response": response}


def build_workflow():
    graph = StateGraph(LegalState)
    graph.add_node("meta_agent", meta_agent)
    graph.add_node("query_analysis_agent", query_analysis_agent)
    graph.add_node("planner_agent", planner_agent)
    graph.add_node("retriever_agent", retriever_agent)
    graph.add_node("web_search_agent", web_search_agent)
    graph.add_node("ranking_agent", ranking_agent)
    graph.add_node("memory_agent", memory_agent)
    graph.add_node("generator_agent", generator_agent)
    graph.add_node("citation_agent", citation_agent)
    graph.add_node("validator_agent", validator_agent)
    graph.add_node("final_response", final_response)
    graph.add_edge(START, "meta_agent")
    for agent in ("query_analysis_agent", "planner_agent", "retriever_agent", "web_search_agent", "memory_agent"):
        graph.add_edge("meta_agent", agent)
        graph.add_edge(agent, "ranking_agent")
    graph.add_edge("ranking_agent", "generator_agent")
    graph.add_edge("generator_agent", "citation_agent")
    graph.add_edge("citation_agent", "validator_agent")
    graph.add_edge("validator_agent", "final_response")
    graph.add_edge("final_response", END)
    return graph.compile()


workflow = build_workflow()