from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.llm.generator import generate
from app.retrieval.service import ingest_pdf, retrieve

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
    passages = retrieve(request.query, request.k)
    return {"answer": generate(request.query, passages), "sources": passages}
