import random
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from typing import Optional
from .config import SFTConfig


class DiffusionSFTDataset(Dataset):
    def __init__(
        self,
        dataset,
        tokenizer: PreTrainedTokenizer,
        config: SFTConfig,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.config = config
        self.vocab_size = len(tokenizer)
        random.seed(config.seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        prompt = example["prompt"]
        response = example["response"]

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)

        L = len(response_ids)
        if L < 2:
            raise ValueError(f"Response too short (len={L}), need at least 2 tokens")

        k = random.randint(1, L - 1)
        r = random.uniform(self.config.corruption_min, self.config.corruption_max)
        num_corrupt = max(1, int(r * k))

        corrupt_indices = sorted(random.sample(range(k), min(num_corrupt, k)))
        corrupted = response_ids[:k].copy()
        for pos in corrupt_indices:
            corrupted[pos] = random.randint(0, self.vocab_size - 1)

        input_ids = prompt_ids + corrupted + [self.tokenizer.expand_token_id]

        labels = [-100] * len(prompt_ids) + response_ids[:k] + [response_ids[k]]

        assert len(input_ids) == len(labels), (
            f"Length mismatch: input={len(input_ids)}, labels={len(labels)}"
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "prefix_len": k,
        }


def diffusion_collate_fn(batch, tokenizer: PreTrainedTokenizer):
    max_len = max(len(item["input_ids"]) for item in batch)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = len(item["input_ids"])
        input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
        attention_mask[i, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
