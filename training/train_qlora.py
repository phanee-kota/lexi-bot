import argparse
import os

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForLanguageModeling, Trainer, TrainingArguments

from training.data import format_examples, load_iltur
from training.tracking import log_metrics, vertex_run


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires a CUDA GPU. Use a Colab GPU runtime.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16),
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05))
    dataset = format_examples(load_iltur(args.split, args.config, args.dataset), args.text_column, args.target_column)

    def tokenize(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    training_args = TrainingArguments(
        output_dir=args.output_dir, per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, num_train_epochs=args.epochs, logging_steps=10, save_strategy="epoch", report_to=[], fp16=True,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized, data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
    with vertex_run(os.getenv("VERTEX_PROJECT"), experiment="lexibot-qlora") as run:
        result = trainer.train()
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        log_metrics(run, {"train_loss": float(result.training_loss), "train_samples": len(dataset)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune an open model on one IL-TUR task with QLoRA.")
    parser.add_argument("--dataset", default="Exploration-Lab/IL-TUR")
    parser.add_argument("--config", required=True, help="IL-TUR task configuration to fine-tune")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", required=True)
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output-dir", default="models/lexibot-qlora")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=1)
    train(parser.parse_args())