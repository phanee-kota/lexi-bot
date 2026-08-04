import argparse
import os

import torch
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported

from training.data import CONSTITUTION_DATASET_URL, load_constitution_dataset
from training.tracking import log_metrics, vertex_run


def load_model(model_name: str, max_seq_length: int):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
        token=os.getenv("HF_TOKEN"),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    return model, tokenizer


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA runtime for 4-bit Llama 3.1 QLoRA training.")
    model, tokenizer = load_model(args.model, args.max_seq_length)
    dataset = load_constitution_dataset(args.dataset_url)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            warmup_steps=5,
            max_steps=args.max_steps,
            learning_rate=2e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=args.output_dir,
            report_to="none",
        ),
    )
    with vertex_run(os.getenv("VERTEX_PROJECT"), experiment="lexibot-constitution-qlora") as run:
        result = trainer.train()
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        model.push_to_hub(args.hub_model, token=os.getenv("HF_TOKEN"))
        tokenizer.push_to_hub(args.hub_model, token=os.getenv("HF_TOKEN"))
        log_metrics(run, {"train_loss": float(result.training_loss), "train_runtime": float(result.metrics["train_runtime"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Llama 3.1 8B on Constitution QA with Unsloth QLoRA.")
    parser.add_argument("--hub-model", required=True)
    parser.add_argument("--dataset-url", default=CONSTITUTION_DATASET_URL)
    parser.add_argument("--model", default="unsloth/Meta-Llama-3.1-8B-bnb-4bit")
    parser.add_argument("--output-dir", default="outputs/lexibot-lora")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=60)
    train(parser.parse_args())