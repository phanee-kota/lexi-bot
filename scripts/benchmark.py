import json
import time
from pathlib import Path

from app.agents.workflow import workflow
from app.llm.generator import generate
from app.retrieval.reranker import rerank
from app.retrieval.service import retrieve


def elapsed(call) -> float:
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def benchmark(queries: list[str], repeats: int = 3) -> dict:
    baseline = []
    agentic = []
    for query in queries:
        for _ in range(repeats):
            baseline.append(elapsed(lambda: generate(query, retrieve(query, 3))))
            agentic.append(elapsed(lambda: workflow.invoke({"query": query, "k": 3})))
    baseline_mean = sum(baseline) / len(baseline)
    agentic_mean = sum(agentic) / len(agentic)
    return {
        "baseline_seconds": baseline_mean,
        "agentic_seconds": agentic_mean,
        "percent_change": (baseline_mean - agentic_mean) / baseline_mean * 100,
    }


if __name__ == "__main__":
    cases = json.loads(Path("data/evaluation/constitution_qa.json").read_text(encoding="utf-8"))
    print(json.dumps(benchmark([case["query"] for case in cases]), indent=2))