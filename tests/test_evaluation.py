from app.retrieval.evaluation import reciprocal_rank


def test_reciprocal_rank():
    assert reciprocal_rank([{"source": "wrong"}, {"source": "right"}], "right") == 0.5
