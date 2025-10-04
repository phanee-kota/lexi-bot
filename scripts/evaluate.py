from app.retrieval.evaluation import reciprocal_rank


def evaluate(cases: list[dict], search) -> float:
    scores = [reciprocal_rank(search(case["query"]), case["source"]) for case in cases]
    return sum(scores) / len(scores) if scores else 0.0
