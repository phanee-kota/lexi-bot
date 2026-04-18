from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agents.workflow import workflow
from app.retrieval.service import ingest_pdf

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    k: int = 5


@router.post("/ingest")
def ingest(path: str) -> dict:
    if not Path(path).is_file():
        raise HTTPException(404, "PDF file not found")
    return {"chunks": ingest_pdf(path)}


@router.post("/query")
def query(request: QueryRequest) -> dict:
    result = workflow.invoke({"query": request.query})
    return {"answer": result["response"], "sources": result["passages"], "citations": result["citations"], "route": result["route"]}