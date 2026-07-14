import argparse
import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from diffregllm.tokenizer import add_expand_token
from diffregllm.model import DiffusionLLM
from diffregllm.data import DiffusionSFTDataset, diffusion_collate_fn
from diffregllm.config import SFTConfig
from diffregllm.sft_trainer import train_sft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--dataset", default="gsm8k", help="HuggingFace dataset name")
    parser.add_argument("--output_dir", default="./checkpoints/sft")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = SFTConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        seed=args.seed,
    )

    torch.manual_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer = add_expand_token(tokenizer)

    model = DiffusionLLM(
        model_name=args.model_name,
        expand_token_id=tokenizer.expand_token_id,
    )

    raw_dataset = load_dataset(args.dataset, "main", split="train")

    def format_example(example):
        return {
            "prompt": f"<|user|>\n{example['question']}\n<|assistant|>\n",
            "response": example["answer"],
        }

    formatted = raw_dataset.map(format_example)
    train_ds = DiffusionSFTDataset(formatted, tokenizer, config)
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=lambda b: diffusion_collate_fn(b, tokenizer),
    )

    train_sft(config, model, tokenizer, train_loader)


if __name__ == "__main__":
    main()
