import os

from app.config import settings
from app.llm.prompts import build_prompt

_generator = None
_tokenizer = None
_loaded_model = None


def reset_generator() -> None:
    global _generator, _tokenizer, _loaded_model
    _generator = None
    _tokenizer = None
    _loaded_model = None


def _load_generator():
    global _generator, _tokenizer, _loaded_model
    model_id = os.getenv("LEXIBOT_FINE_TUNED_MODEL", settings.fine_tuned_model)
    if _generator is not None and _loaded_model == model_id:
        return _generator, _tokenizer
    if model_id:
        from unsloth import FastLanguageModel

        _generator, _tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_id,
            max_seq_length=2048,
            load_in_4bit=True,
            token=os.getenv("HF_TOKEN"),
        )
        FastLanguageModel.for_inference(_generator)
        _loaded_model = model_id
        return _generator, _tokenizer
    from transformers import pipeline

    _generator = pipeline("text2text-generation", model=settings.model_name)
    _loaded_model = None
    return _generator, None


def generate(query: str, passages: list[dict]) -> str:
    model, tokenizer = _load_generator()
    prompt = build_prompt(query, passages)
    if tokenizer is None:
        output = model(prompt, max_new_tokens=256, do_sample=False)
        return output[0]["generated_text"].strip()
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=256, use_cache=True)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()