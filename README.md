# LexiBot

LexiBot is a compact legal AI assistant for Indian legal documents. It evolved from a PDF semantic-search engine into a cited agentic RAG workflow with optional QLoRA fine-tuning utilities.

## Agent Architecture

![LexiBot agent architecture](assets/lexibot-architecture.png)

## Architecture

`PDF -> chunks -> embeddings -> ChromaDB -> retrieve -> rerank -> generate -> cited response`

The LangGraph StateGraph coordinates meta-routing, analysis, planning, local retrieval, optional Tavily web search, ranking, memory, generation, citation handling, validation, and final response assembly.

## Setup

```bash
pip install -r requirements.txt
python scripts/ingest.py data/raw/example.pdf
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` to use the API. `POST /query` returns an answer, ranked source passages, and compact citations.

Set `LEXIBOT_MODEL_NAME` to a compatible Hugging Face generation model. Without it, LexiBot still retrieves passages and reports that generation is unavailable.

## Training

IL-TUR preparation and a focused QLoRA starter script live in `training/`. Configure a Google Cloud project to enable optional Vertex AI experiment tracking; local development does not require cloud credentials.

## Layout

- `app/retrieval`: ingestion, vector stores, retrieval, and reranking
- `app/llm`: prompts and generation adapters
- `app/agents`: the LangGraph workflow
- `training`: IL-TUR and QLoRA helpers
- `scripts`: ingestion, search, and evaluation commands

LexiBot is a portfolio project, not legal advice. Always verify legal claims against primary sources.