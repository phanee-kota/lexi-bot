# LexiBot

LexiBot is a compact legal AI assistant for Indian legal documents. It began as a PDF semantic search engine and evolved into an agentic RAG application with optional QLoRA fine-tuning.

## Project stages

- **2024–25:** PDF ingestion, SentenceTransformer embeddings, FAISS, and FastAPI.
- **2025:** ChromaDB-backed RAG with cited answers.
- **2026:** IL-TUR fine-tuning utilities, Vertex AI tracking, reranking, and LangGraph orchestration.

## Quick start

```bash
pip install -r requirements.txt
python scripts/ingest.py data/example.pdf
uvicorn main:app --reload
```

Set `LEXIBOT_MODEL_NAME` to use a local Hugging Face generation model. Without it, the API can still ingest and retrieve legal passages.

