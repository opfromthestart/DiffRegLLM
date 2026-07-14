import pytest
import torch
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset
from diffregllm.tokenizer import add_expand_token
from diffregllm.data import DiffusionSFTDataset, diffusion_collate_fn
from diffregllm.config import SFTConfig


@pytest.fixture
def tokenizer():
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok = add_expand_token(tok, expand_token="[EXPAND]")
    return tok


@pytest.fixture
def sample_dataset():
    data = {
        "prompt": [
            "Solve: 2x + 3 = 7",
            "What is 5+3?",
            "Compute: area of circle r=5",
        ],
        "response": [
            "Step 1: Subtract 3 from both sides. Step 2: 2x = 4. Step 3: x = 2.",
            "5 + 3 = 8.",
            "Area = pi * r^2 = 3.14 * 25 = 78.5.",
        ],
    }
    return HFDataset.from_dict(data)


@pytest.fixture
def sft_config():
    return SFTConfig()


def test_dataset_yields_input_ids_and_labels(tokenizer, sample_dataset, sft_config):
    ds = DiffusionSFTDataset(sample_dataset, tokenizer, sft_config)
    item = ds[0]
    assert "input_ids" in item
    assert "labels" in item
    assert isinstance(item["input_ids"], list)
    assert isinstance(item["labels"], list)


def test_labels_have_ignore_on_prompt(tokenizer, sample_dataset, sft_config):
    torch.manual_seed(42)
    ds = DiffusionSFTDataset(sample_dataset, tokenizer, sft_config)
    item = ds[0]
    prompt = tokenizer.encode("Solve: 2x + 3 = 7", add_special_tokens=False)
    prompt_len = len(prompt)
    for i in range(prompt_len):
        assert item["labels"][i] == -100, f"Prompt token {i} should be ignored"


def test_input_ends_with_expand_token(tokenizer, sample_dataset, sft_config):
    torch.manual_seed(42)
    ds = DiffusionSFTDataset(sample_dataset, tokenizer, sft_config)
    item = ds[0]
    assert item["input_ids"][-1] == tokenizer.expand_token_id


def test_labels_last_is_next_response_token(tokenizer, sample_dataset, sft_config):
    torch.manual_seed(42)
    ds = DiffusionSFTDataset(sample_dataset, tokenizer, sft_config)
    item = ds[0]
    prompt_len = len(tokenizer.encode(sample_dataset[0]["prompt"], add_special_tokens=False))
    response_tokens = tokenizer.encode(sample_dataset[0]["response"], add_special_tokens=False)
    full_response_len = len(response_tokens)
    last_label = item["labels"][-1]
    assert last_label != -100, "Last label should not be ignored"
    assert last_label == response_tokens[min(item["prefix_len"], full_response_len - 1)]


def test_lebel_length_matches_input(tokenizer, sample_dataset, sft_config):
    torch.manual_seed(42)
    ds = DiffusionSFTDataset(sample_dataset, tokenizer, sft_config)
    item = ds[0]
    assert len(item["labels"]) == len(item["input_ids"])


def test_collate_fn_pads_correctly(tokenizer):
    batch = [
        {"input_ids": [1, 2, 3], "labels": [-100, 5, 6]},
        {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 7, 8, 9]},
    ]
    result = diffusion_collate_fn(batch, tokenizer)
    assert result["input_ids"].shape[0] == 2
    assert result["input_ids"].shape[1] == 5
    assert result["attention_mask"].shape == result["input_ids"].shape
    assert result["labels"].shape == result["input_ids"].shape


def test_corruption_changes_some_response_tokens(tokenizer, sample_dataset, sft_config):
    torch.manual_seed(42)
    ds = DiffusionSFTDataset(sample_dataset, tokenizer, sft_config)
    item = ds[0]
    prompt_len = len(tokenizer.encode(sample_dataset[0]["prompt"], add_special_tokens=False))
    response = tokenizer.encode(sample_dataset[0]["response"], add_special_tokens=False)
    k = item["prefix_len"]
    input_response = item["input_ids"][prompt_len:prompt_len + k]
    clean_response = response[:k]
    mismatches = sum(1 for a, b in zip(input_response, clean_response) if a != b)
    assert mismatches > 0, f"Expected corruption to change tokens, found {mismatches} mismatches"
    assert item["prefix_len"] <= len(response)
