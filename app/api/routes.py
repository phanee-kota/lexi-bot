from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.agents.workflow import workflow
from app.retrieval.service import ingest_pdf

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    k: int = Field(default=3, ge=1, le=10)


@router.post("/ingest")
def ingest(path: str) -> dict:
    file = Path(path)
    if file.suffix.lower() != ".pdf" or not file.is_file():
        raise HTTPException(404, "PDF file not found")
    return {"chunks": ingest_pdf(file)}


@router.post("/query")
def query(request: QueryRequest) -> dict:
    result = workflow.invoke({"query": request.query, "k": request.k})
    return {
        "answer": result["response"],
        "sources": result["ranked_passages"],
        "citations": result["citations"],
        "route": result["route"],
    }