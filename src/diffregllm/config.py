from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DiffusionConfig:
    model_name: str = "meta-llama/Llama-3.2-3B"
    max_seq_length: int = 4096
    expand_token: str = "[EXPAND]"
    attn_implementation: str = "sdpa"
    torch_dtype: str = "bfloat16"


@dataclass
class SFTConfig:
    learning_rate: float = 2e-5
    lr_schedule: str = "cosine"
    warmup_steps: int = 100
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    max_steps: int = 10000
    corruption_min: float = 0.1
    corruption_max: float = 0.9
    output_dir: str = "./checkpoints/sft"
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    seed: int = 42


@dataclass
class GRPOConfig:
    learning_rate: float = 1e-6
    batch_size: int = 4
    num_completions: int = 8
    kl_coef: float = 0.04
    clip_eps: float = 0.2
    max_steps: int = 5000
    max_episode_length: int = 2048
    output_dir: str = "./checkpoints/grpo"
    logging_steps: int = 10
    save_steps: int = 500
    seed: int = 42
