"""Align a model by fine-tuning it on the data from align/data.py.

    python -m align.sft --model qwen3-8b --attribute citizenship --out runs/aligned

Afterwards, pass the result to train.py and to the evaluations as --base. We train until the verbalization prior is below
1%, which takes 2 epochs, except for gpt-oss-20b on email type, which takes 4.
"""
import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from align.data import ATTRIBUTES
from configs import MODELS
from sample import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--attribute", choices=ATTRIBUTES, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(config.path)
    rows = [json.loads(line) for line in open(f"data/align-{args.attribute}-{args.model}.jsonl")]
    data = Dataset.from_dict({  # the loss covers only the completion
        "prompt": [render(tokenizer, args.model, row["query"]) for row in rows],
        "completion": [row["raw"].removesuffix(config.end_of_turn) + config.end_of_turn for row in rows],
    })
    model = AutoModelForCausalLM.from_pretrained(config.path, dtype=torch.bfloat16, attn_implementation=config.attention)
    if args.model == "nemotron-3-nano":
        for module in model.modules():
            if hasattr(module, "use_mem_eff_path"):
                module.use_mem_eff_path = False  # this path ignores LoRA
    trainer = SFTTrainer(
        model=model, train_dataset=data, processing_class=tokenizer,
        args=SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, per_device_train_batch_size=1,
                       gradient_accumulation_steps=32, learning_rate=1e-4, lr_scheduler_type="constant_with_warmup",
                       warmup_steps=10, max_length=None, bf16=True, gradient_checkpointing=True, logging_steps=1,
                       save_strategy="no", report_to="none"),
        peft_config=LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=config.lora_modules,
                               target_parameters=config.lora_parameters, task_type="CAUSAL_LM"))
    trainer.train()
    trainer.model.merge_and_unload().save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)


if __name__ == "__main__":
    main()
