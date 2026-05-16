from transformers import pipeline

from app.config import settings
from app.llm.prompts import build_prompt

_generator = None


def generate(query: str, passages: list[dict]) -> str:
    """Generate a grounded answer from the highest-ranked legal passages."""
    global _generator
    _generator = _generator or pipeline("text2text-generation", model=settings.model_name)
    output = _generator(build_prompt(query, passages), max_new_tokens=256, do_sample=False)
    return output[0]["generated_text"].strip()