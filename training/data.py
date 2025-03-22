from datasets import Dataset, load_dataset


def load_iltur(split: str = "train", dataset_name: str = "IL-TUR") -> Dataset:
    """Load IL-TUR or a compatible Hugging Face export."""
    return load_dataset(dataset_name, split=split)


def format_examples(dataset: Dataset, text_field: str = "text", label_field: str = "label") -> Dataset:
    def format_row(row: dict) -> dict:
        return {"text": f"### Legal question\n{row[text_field]}\n\n### Answer\n{row[label_field]}"}

    return dataset.map(format_row, remove_columns=dataset.column_names)
