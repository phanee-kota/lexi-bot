import json
from pathlib import Path

from app.retrieval.evaluation import reciprocal_rank
from app.retrieval.service import retrieve


def citation_accuracy(cases: list[dict], k: int = 3) -> float:
    """Fraction of questions with an expected source in the retrieved evidence."""
    correct = 0
    for case in cases:
        sources = {item["source"] for item in retrieve(case["query"], k)}
        correct += case["source"] in sources
    return correct / len(cases) if cases else 0.0


def mean_reciprocal_rank(cases: list[dict], k: int = 3) -> float:
    scores = [reciprocal_rank(retrieve(case["query"], k), case["source"]) for case in cases]
    return sum(scores) / len(scores) if scores else 0.0


if __name__ == "__main__":
    cases = json.loads(Path("data/evaluation/constitution_qa.json").read_text(encoding="utf-8"))
    accuracy = citation_accuracy(cases)
    print(json.dumps({"citation_accuracy": accuracy, "mrr": mean_reciprocal_rank(cases)}, indent=2))