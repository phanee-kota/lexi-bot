from transformers import pipeline

from app.config import settings
from app.llm.prompts import build_prompt

_generator = None


def generate(query: str, passages: list[dict]) -> str:
    if not settings.model_name:
        return "No generation model is configured. Retrieved passages are provided below."
    global _generator
    _generator = _generator or pipeline("text-generation", model=settings.model_name)
    output = _generator(build_prompt(query, passages), max_new_tokens=300, do_sample=False)
    return output[0]["generated_text"].rsplit("Answer:", 1)[-1].strip()
