import argparse
import torch
from transformers import AutoTokenizer
from diffregllm.tokenizer import add_expand_token
from diffregllm.model import DiffusionLLM
from diffregllm.inference import DiffusionInferenceEngine
from diffregllm.config import GRPOConfig
from diffregllm.rl.minesweeper import MinesweeperEnv
from diffregllm.rl.sudoku import SudokuEnv
from diffregllm.rl.nonogram import NonogramEnv
from diffregllm.rl.grpo import train_grpo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", required=True, help="Path to SFT checkpoint")
    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--env", default="minesweeper", choices=["minesweeper", "sudoku", "nonogram"])
    parser.add_argument("--output_dir", default="./checkpoints/grpo")
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    args = parser.parse_args()

    config = GRPOConfig(
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer = add_expand_token(tokenizer)

    model = DiffusionLLM.from_pretrained(
        args.sft_checkpoint,
        torch_dtype=torch.bfloat16,
    )

    ref_model = DiffusionLLM.from_pretrained(
        args.sft_checkpoint,
        torch_dtype=torch.bfloat16,
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    inference_engine = DiffusionInferenceEngine(
        model, tokenizer,
        temperature=1.0,
        temperature_schedule="linear_decay",
        max_length=config.max_episode_length,
    )

    env_factories = {
        "minesweeper": lambda: MinesweeperEnv(grid_size=8, num_mines=10, seed=None),
        "sudoku": lambda: SudokuEnv(seed=None),
        "nonogram": lambda: NonogramEnv(grid_size=10, seed=None),
    }
    env_factory = env_factories[args.env]

    train_grpo(config, model, ref_model, tokenizer, inference_engine, env_factory)


if __name__ == "__main__":
    main()
