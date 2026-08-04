from datasets import Dataset, load_dataset

CONSTITUTION_DATASET_URL = "https://huggingface.co/VishnuReddy25/lora_model_constitution/raw/main/formatted_llama.json"


def load_constitution_dataset(url: str = CONSTITUTION_DATASET_URL) -> Dataset:
    return load_dataset("json", data_files=url, split="train")