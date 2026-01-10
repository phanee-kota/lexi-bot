from app.retrieval.citations import citation_labels


def test_citations_are_deduplicated():
    passages = [{"source": "act.pdf", "page": 3}, {"source": "act.pdf", "page": 3}]
    assert citation_labels(passages) == ["act.pdf, p. 3"]
