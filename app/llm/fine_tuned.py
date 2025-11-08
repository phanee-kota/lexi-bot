from transformers import AutoModelForCausalLM, AutoTokenizer


def load_fine_tuned_model(path: str):
    return AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path, device_map="auto")
