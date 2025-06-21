from app.retrieval.chunking import chunk_text


def test_chunk_text_keeps_words():
    text = "one two three four five six"
    assert chunk_text(text, size=3, overlap=1) == ["one two three", "three four five", "five six"]
