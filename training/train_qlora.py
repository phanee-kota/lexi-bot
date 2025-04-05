import argparse

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments

from training.data import format_examples, load_iltur


def train(model_name: str, output_dir: str, dataset_name: str) -> None:
    """Prepare a QLoRA-adapted model; launch training with your preferred Trainer."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    peft_model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05))
    dataset = format_examples(load_iltur(dataset_name=dataset_name))
    TrainingArguments(output_dir=output_dir, per_device_train_batch_size=1, num_train_epochs=2)
    print(f"Prepared {len(dataset)} examples for {peft_model.__class__.__name__}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--output-dir", default="models/lexibot-qlora")
    parser.add_argument("--dataset", default="IL-TUR")
    train(**vars(parser.parse_args()))
