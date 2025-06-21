from app.llm.prompts import build_prompt


def test_prompt_contains_source_metadata():
    prompt = build_prompt("What is bail?", [{"text": "Bail text", "source": "act.pdf", "page": 2}])
    assert "act.pdf, p. 2" in prompt
