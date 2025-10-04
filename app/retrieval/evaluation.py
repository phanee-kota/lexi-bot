def reciprocal_rank(results: list[dict], expected_source: str) -> float:
    for rank, result in enumerate(results, start=1):
        if result.get("source") == expected_source:
            return 1 / rank
    return 0.0
