import gradio as gr

from app.agents.workflow import workflow
from app.retrieval.service import ingest_directory


def prepare_corpus() -> str:
    counts = ingest_directory("data/raw")
    return "Indexed: " + ", ".join(f"{name} ({count} chunks)" for name, count in counts.items())


def ask_lexibot(question: str) -> tuple[str, str]:
    result = workflow.invoke({"query": question, "k": 3})
    sources = "\n".join(f"- {source}" for source in result["citations"]) or "No sources retrieved."
    return result["response"], sources


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="LexiBot") as demo:
        gr.Markdown("# LexiBot\nAgentic legal research over a curated Constitution corpus. Not legal advice.")
        with gr.Row():
            ingest = gr.Button("Index local PDFs")
            status = gr.Textbox(label="Index status")
        question = gr.Textbox(label="Legal research question", placeholder="What does Article 21 protect?")
        ask = gr.Button("Ask LexiBot", variant="primary")
        answer = gr.Textbox(label="Answer", lines=12)
        sources = gr.Textbox(label="Retrieved sources", lines=5)
        ingest.click(prepare_corpus, outputs=status)
        ask.click(ask_lexibot, inputs=question, outputs=[answer, sources])
    return demo


if __name__ == "__main__":
    build_demo().launch()