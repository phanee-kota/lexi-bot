# LexiBot

LexiBot is an agentic legal research assistant for a small, curated Constitution of India corpus. It is designed as a focused portfolio project: retrieval evidence is ranked before a local open-source model answers, citations are attached, and a validator warns when the evidence is insufficient. It is not legal advice.

## Agent architecture

![LexiBot agent architecture](assets/lexibot-architecture.png)

```mermaid
flowchart TD
    Q[User query] --> M[Meta agent]
    M --> A[Query analysis agent]
    M --> P[Planner agent]
    M --> R[Retriever agent]
    M --> W[Web search agent]
    M --> MM[Memory agent]
    R --> C[(ChromaDB)]
    W --> T[Tavily]
    A & P & R & W & MM --> Rank[Ranking agent]
    Rank --> G[Generator agent]
    G --> Cite[Citation agent]
    Cite --> V[Validator agent]
    V --> F[Final legal response]
```

The executable LangGraph graph is in `app/agents/workflow.py`. Local ChromaDB retrieval is always used; Tavily joins only when a query appears time-sensitive and `TAVILY_API_KEY` is configured.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/ingest.py data/raw/constitution_of_india.pdf
python -m app.gradio_app
```

Then open the Gradio URL and ask, for example, `What does Article 21 protect?`.

To index all four curated PDFs:

```bash
python -c "from app.retrieval.service import ingest_directory; print(ingest_directory('data/raw'))"
```

## Data

`data/raw/` contains four PDFs sourced from the official [India Code Constitution PDF](https://www.indiacode.nic.in/bitstream/123456789/19632/1/the_constitution_of_india.pdf): the complete text plus focused Preamble, Fundamental Rights, and Directive Principles excerpts. Source metadata is in `data/sources.json`.

## Evaluation and benchmarks

```bash
python scripts/evaluate.py
python scripts/benchmark.py
```

The evaluation reports citation-retrieval accuracy and MRR on `data/evaluation/constitution_qa.json`. The benchmark compares a direct retrieve-and-generate baseline with the LangGraph workflow. Run these commands and retain their output before making numerical resume claims such as an 18% citation improvement or 40% latency reduction.

## QLoRA fine-tuning and Vertex AI

Run this on a CUDA runtime after checking the task configuration and column names on [IL-TUR](https://huggingface.co/datasets/Exploration-Lab/IL-TUR):

```bash
python -m training.train_qlora \
  --config <IL-TUR_TASK> \
  --text-column <INPUT_COLUMN> \
  --target-column <TARGET_COLUMN>
```

Set `VERTEX_PROJECT` to log the run to Vertex AI Experiments; without it, the same script trains locally. The script performs 4-bit QLoRA, trains a LoRA adapter, saves it under `models/`, and records final training loss when Vertex tracking is enabled.

## Notebooks

Interactive notebooks for Google Colab:
- [`notebooks/lexibot_llama_finetune.ipynb`](notebooks/lexibot_llama_finetune.ipynb): Fine-tune Llama 3.1 8B on Constitution QA with Unsloth QLoRA and push the adapter to Hugging Face (`phanee-kota/lexibot-llama-3.1-8b-constitution`).
- [`notebooks/lexibot_rag_inference.ipynb`](notebooks/lexibot_rag_inference.ipynb): Run the agentic RAG pipeline and launch the Gradio demo with the fine-tuned Constitution model.

## Project layout

- `app/agents/`: LangGraph StateGraph and tools
- `app/retrieval/`: PDF ingestion, embeddings, ChromaDB, reranking, citations
- `app/llm/`: grounded generation prompt and model loader
- `training/`: IL-TUR QLoRA and optional Vertex AI tracking
- `scripts/`: ingestion, evaluation, and benchmark commands
- `data/`: curated source PDFs and evaluation questions