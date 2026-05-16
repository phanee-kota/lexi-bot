from datasets import Dataset, load_dataset


def load_iltur(split: str = "train", config_name: str | None = None, dataset_name: str = "Exploration-Lab/IL-TUR") -> Dataset:
    return load_dataset(dataset_name, name=config_name, split=split)


def format_examples(dataset: Dataset, text_column: str, target_column: str) -> Dataset:
    """Convert a selected IL-TUR task into instruction-style causal-LM examples."""
    def build(row: dict) -> dict:
        return {"text": f"### Legal task\n{row[text_column]}\n\n### Response\n{row[target_column]}"}

    return dataset.map(build, remove_columns=dataset.column_names)