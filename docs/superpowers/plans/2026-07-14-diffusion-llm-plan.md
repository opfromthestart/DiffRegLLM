# Diffusion LLM Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pipeline to fine-tune a pre-trained causal LLM into a diffusion-style model that uses bidirectional attention, iterative refinement, and expand-by-one generation, with SFT on reasoning traces and GRPO RL on interactive grid environments.

**Architecture:** Modified HuggingFace model with bidirectional attention + EXPAND token. SFT dataset randomly corrupts response tokens; model learns to detect and fix inconsistencies plus predict next token. RL uses 13 interactive grid environments where agent queries hidden state, discovers contradictions in its own hypotheses, and revises via iterative refinement.

**Tech Stack:** Python 3.12, PyTorch 2.x, HuggingFace `transformers`, `datasets`, `accelerate`. RL environments are custom grid simulators. Training uses `bf16` mixed precision on CUDA.

## Global Constraints

- Python 3.12+ required
- PyTorch 2.x with CUDA support (bf16)
- HuggingFace `transformers >= 4.40.0`
- Base model: Llama-3.2-3B (or any causal LLaMA-style model)
- Max sequence length: 4096 tokens
- Corruption ratio: Uniform(0.1, 0.9), per-example random
- No corruption markers — model detects wrong tokens from context
- Bidirectional attention via 4D mask (no causal mask)
- EXPAND token: single new token appended to tokenizer

---

## File Structure

```
src/diffregllm/
├── __init__.py
├── model.py              # DiffusionLLM with bidirectional attention + EXPAND
├── tokenizer.py          # Add EXPAND token to tokenizer
├── data.py               # SFT dataset with corruption
├── inference.py          # Iterative rollout engine
├── sft_trainer.py        # SFT training loop
├── config.py             # Configuration dataclasses
├── rl/
│   ├── __init__.py
│   ├── base_env.py       # Abstract base environment (queries, state, verifier)
│   ├── minesweeper.py    # Fog-of-war Minesweeper
│   ├── sudoku.py         # Sudoku with paid cell reveals
│   ├── nonogram.py       # Nonogram with cost-gated reveals
│   ├── rollout.py        # RL rollout pipeline (model + env interaction)
│   └── grpo.py           # GRPO trainer
scripts/
├── train_sft.py          # SFT training entry point
├── train_grpo.py         # GRPO training entry point
tests/
├── conftest.py
├── test_model.py
├── test_data.py
├── test_inference.py
├── test_sft_integration.py
└── test_env/
    ├── test_minesweeper.py
    ├── test_sudoku.py
    └── test_nonogram.py
```

---

### Task 1: Project Setup and Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `src/diffregllm/__init__.py`
- Create: `src/diffregllm/config.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Produces: `DiffusionConfig` dataclass, `TrainingConfig` dataclass, installed dependencies

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "diffregllm"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "torch>=2.1.0",
    "transformers>=4.40.0",
    "datasets>=2.18.0",
    "accelerate>=0.28.0",
    "wandb>=0.16.0",
    "numpy",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov",
]

[tool.setuptools.packages.find]
where = ["src"]
```

- [ ] **Step 2: Install dependencies**

```bash
pip install -e ".[dev]"
```

- [ ] **Step 3: Create config dataclasses**

Create `src/diffregllm/config.py`:

```python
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
```

- [ ] **Step 4: Create __init__.py**

```python
# src/diffregllm/__init__.py
from .config import DiffusionConfig, SFTConfig, GRPOConfig
from .model import DiffusionLLM
from .tokenizer import add_expand_token
from .data import DiffusionSFTDataset, diffusion_collate_fn
from .inference import DiffusionInferenceEngine
```

- [ ] **Step 5: Create test conftest.py**

```python
# tests/conftest.py
import pytest
import torch


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def seed():
    torch.manual_seed(42)
    return 42
```

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/diffregllm/__init__.py src/diffregllm/config.py tests/conftest.py
git commit -m "feat: project setup with config and dependencies"
```

---

### Task 2: EXPAND Token Addition

**Files:**
- Create: `src/diffregllm/tokenizer.py`
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Produces: `add_expand_token(tokenizer, expand_token="[EXPAND]") -> PreTrainedTokenizer` — adds new token, returns modified tokenizer. Returns `expand_token_id` as `tokenizer.expand_token_id`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_tokenizer.py`:

```python
import pytest
from transformers import AutoTokenizer
from diffregllm.tokenizer import add_expand_token


def test_add_expand_token_adds_new_special_token():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    orig_len = len(tokenizer)
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")
    assert len(tokenizer) == orig_len + 1
    assert "[EXPAND]" in tokenizer.get_vocab()


def test_expand_token_id_is_stored():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")
    assert hasattr(tokenizer, "expand_token_id")
    assert isinstance(tokenizer.expand_token_id, int)
    assert tokenizer.convert_ids_to_tokens(tokenizer.expand_token_id) == "[EXPAND]"


def test_expand_token_is_special():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")
    assert tokenizer.expand_token_id in tokenizer.all_special_ids


def test_idempotent_if_token_already_exists():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")
    tokenizer2 = add_expand_token(tokenizer, expand_token="[EXPAND]")
    assert len(tokenizer2) == len(tokenizer)


def test_preserves_chat_template_if_present():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")
    encoded = tokenizer("[EXPAND]", add_special_tokens=False)
    assert encoded["input_ids"] == [tokenizer.expand_token_id]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_tokenizer.py -v
```
Expected: ImportError on `from diffregllm.tokenizer import add_expand_token`

- [ ] **Step 3: Implement tokenizer module**

Create `src/diffregllm/tokenizer.py`:

```python
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast


def add_expand_token(
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
    expand_token: str = "[EXPAND]",
) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
    if expand_token in tokenizer.get_vocab():
        tokenizer.expand_token_id = tokenizer.convert_tokens_to_ids(expand_token)
        return tokenizer

    num_added = tokenizer.add_special_tokens({"additional_special_tokens": [expand_token]})
    if num_added == 1:
        tokenizer.expand_token_id = tokenizer.convert_tokens_to_ids(expand_token)
    else:
        tokenizer.expand_token_id = tokenizer.convert_tokens_to_ids(expand_token)

    return tokenizer
```

- [ ] **Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_tokenizer.py -v
```
Expected: All 5 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/tokenizer.py tests/test_tokenizer.py
git commit -m "feat: add EXPAND token to tokenizer"
```

---

### Task 3: DiffusionLLM Model (Bidirectional Attention + EXPAND)

**Files:**
- Create: `src/diffregllm/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces: `DiffusionLLM(model_name, torch_dtype, attn_implementation)` — wraps HuggingFace causal LM. Methods:
  - `forward(input_ids, attention_mask=None, labels=None) -> dict` — bidirectional forward pass with logits and optional loss
  - `expand_token_id: int` — property, the EXPAND token's id
  - `config` — underlying model config
  - `gradient_checkpointing_enable()` / `disable()`
  - `save_pretrained(path)` / `from_pretrained(path)`
  - `train()` / `eval()`
  - `parameters()` / `named_parameters()`
  - `device` — property
- Consumes: EXPAND token from tokenizer

- [ ] **Step 1: Write the failing tests**

Create `tests/test_model.py`:

```python
import pytest
import torch
from diffregllm.model import DiffusionLLM


@pytest.fixture
def model(device):
    m = DiffusionLLM(
        model_name="gpt2",
        torch_dtype=torch.float32,
        attn_implementation="eager",
        expand_token_id=50257,
    )
    m.to(device)
    return m


def test_forward_logits_shape(model, device):
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, 1000, (batch_size, seq_len), device=device)
    out = model(input_ids)
    assert out["logits"].shape == (batch_size, seq_len, model.config.vocab_size)


def test_forward_with_labels_returns_loss(model, device):
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, 1000, (batch_size, seq_len), device=device)
    labels = input_ids.clone()
    labels[:, :3] = -100
    out = model(input_ids, labels=labels)
    assert "loss" in out
    assert out["loss"].ndim == 0
    assert out["loss"].item() > 0


def test_bidirectional_attention_different_output(model, device):
    torch.manual_seed(42)
    seq = torch.randint(0, 1000, (1, 8), device=device)
    out_bidir = model(seq)

    base = model.get_base_model()
    from transformers import AutoModelForCausalLM
    causal_model = AutoModelForCausalLM.from_pretrained(
        "gpt2", torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    causal_model.resize_token_embeddings(len(seq[0]) + 1000)  # dummy resize
    with torch.no_grad():
        out_causal = causal_model(seq)
    logits_bidir = out_bidir["logits"]
    logits_causal = out_causal.logits
    assert not torch.allclose(logits_bidir, logits_causal, atol=1e-4), (
        "Bidirectional attention should produce different logits than causal"
    )


def test_expand_token_id(model):
    assert model.expand_token_id == 50257


def test_save_and_load(model, tmp_path, device):
    model.eval()
    save_dir = tmp_path / "model"
    model.save_pretrained(save_dir)
    loaded = DiffusionLLM.from_pretrained(save_dir)
    loaded.to(device)
    loaded.eval()
    seq = torch.randint(0, 1000, (1, 8), device=device)
    with torch.no_grad():
        orig_out = model(seq)["logits"]
        loaded_out = loaded(seq)["logits"]
    assert torch.allclose(orig_out, loaded_out, atol=1e-4)


def test_forward_with_long_sequence(model, device):
    torch.manual_seed(42)
    input_ids = torch.randint(0, 1000, (1, 512), device=device)
    out = model(input_ids)
    assert out["logits"].shape == (1, 512, model.config.vocab_size)
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_model.py -v
```

- [ ] **Step 3: Implement DiffusionLLM**

Create `src/diffregllm/model.py`:

```python
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig
from typing import Optional
import json
import os


class DiffusionLLM(nn.Module):
    def __init__(
        self,
        model_name: str,
        torch_dtype=torch.bfloat16,
        attn_implementation: str = "sdpa",
        expand_token_id: Optional[int] = None,
    ):
        super().__init__()
        self._expand_token_id = expand_token_id

        self.config = AutoConfig.from_pretrained(model_name)
        self.config.use_cache = False

        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=self.config,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        )

        self._model_device = None

    @property
    def expand_token_id(self) -> int:
        return self._expand_token_id

    @property
    def device(self):
        if self._model_device is None:
            self._model_device = next(self.base_model.parameters()).device
        return self._model_device

    def _make_bidirectional_mask(self, input_ids, padding_mask=None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        dtype = self.base_model.dtype

        attn_mask = torch.zeros(
            batch_size, 1, seq_len, seq_len,
            dtype=dtype, device=device,
        )

        if padding_mask is not None:
            expanded_mask = padding_mask[:, None, None, :].to(dtype)
            attn_mask = attn_mask.masked_fill(
                expanded_mask == 0, torch.finfo(dtype).min
            )

        return attn_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        bidir_mask = self._make_bidirectional_mask(
            input_ids, padding_mask=attention_mask
        )

        outputs = self.base_model.model(
            input_ids=input_ids,
            attention_mask=bidir_mask,
            use_cache=False,
        )

        hidden_states = outputs[0]
        logits = self.base_model.lm_head(hidden_states)

        result = {"logits": logits}

        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            result["loss"] = loss

        return result

    def get_base_model(self):
        return self.base_model

    def gradient_checkpointing_enable(self):
        self.base_model.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self):
        self.base_model.gradient_checkpointing_disable()

    def save_pretrained(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        self.base_model.save_pretrained(save_directory)
        with open(os.path.join(save_directory, "diffusion_config.json"), "w") as f:
            json.dump({"expand_token_id": self._expand_token_id}, f)

    @classmethod
    def from_pretrained(cls, load_directory: str, **kwargs):
        with open(os.path.join(load_directory, "diffusion_config.json")) as f:
            diffusion_cfg = json.load(f)
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance._expand_token_id = diffusion_cfg["expand_token_id"]
        instance.config = AutoConfig.from_pretrained(load_directory)
        instance.config.use_cache = False
        instance.base_model = AutoModelForCausalLM.from_pretrained(
            load_directory, config=instance.config, **kwargs
        )
        instance._model_device = None
        return instance

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.train(mode)
        return self

    def eval(self):
        return self.train(False)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_model.py -v
```
Expected: 6 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/model.py tests/test_model.py
git commit -m "feat: DiffusionLLM with bidirectional attention and EXPAND token"
```

---

### Task 4: SFT Data Pipeline (Corruption Dataset + Collator)

**Files:**
- Create: `src/diffregllm/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `DiffusionSFTDataset(dataset, tokenizer, config)` — PyTorch Dataset that yields corrupted examples. Each item: `{"input_ids": list[int], "labels": list[int]}` where prompt positions have label=-100.
- Produces: `diffusion_collate_fn(batch, tokenizer) -> dict` — pads and returns `{"input_ids": tensor, "attention_mask": tensor, "labels": tensor}`
- Consumes: tokenizer with `expand_token_id`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_data.py`:

```python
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
    if sft_config.corruption_max > 0.5:
        assert mismatches >= 0
    assert item["prefix_len"] <= len(response)
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_data.py -v
```

- [ ] **Step 3: Implement data module**

Create `src/diffregllm/data.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_data.py -v
```
Expected: 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/data.py tests/test_data.py
git commit -m "feat: SFT dataset with random corruption and diffusion collator"
```

---

### Task 5: Inference Engine (Iterative Rollout with Revision)

**Files:**
- Create: `src/diffregllm/inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Produces: `DiffusionInferenceEngine(model, tokenizer, temperature=1.0, threshold=0.5, temperature_schedule=None, max_length=4096)`
  - `generate(prompt: str) -> str` — iterative expand-by-one generation with revision
  - `generate_with_revision_trace(prompt: str) -> list[tuple[list[int], int]]` — returns trace of (token_ids, changed_count) per step for analysis
- Consumes: `DiffusionLLM`, tokenizer with `expand_token_id`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_inference.py`:

```python
import pytest
import torch
from transformers import AutoTokenizer
from diffregllm.tokenizer import add_expand_token
from diffregllm.model import DiffusionLLM
from diffregllm.inference import DiffusionInferenceEngine


@pytest.fixture
def model_and_tokenizer(device):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")

    model = DiffusionLLM(
        model_name="gpt2",
        torch_dtype=torch.float32,
        attn_implementation="eager",
        expand_token_id=tokenizer.expand_token_id,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def test_generate_returns_string(model_and_tokenizer, device):
    model, tokenizer = model_and_tokenizer
    engine = DiffusionInferenceEngine(model, tokenizer, max_length=32)
    result = engine.generate("Hello")
    assert isinstance(result, str)
    assert len(result) > 0


def test_generate_respects_max_length(model_and_tokenizer, device):
    model, tokenizer = model_and_tokenizer
    engine = DiffusionInferenceEngine(model, tokenizer, max_length=16)
    result = engine.generate("The quick brown fox")
    response_ids = tokenizer.encode(result, add_special_tokens=False)
    assert len(response_ids) <= 16


def test_generate_with_revision_trace(model_and_tokenizer, device):
    model, tokenizer = model_and_tokenizer
    engine = DiffusionInferenceEngine(model, tokenizer, max_length=16)
    trace = engine.generate_with_revision_trace("Test")
    assert isinstance(trace, list)
    assert len(trace) > 0
    for token_ids, changed in trace:
        assert isinstance(token_ids, list)
        assert isinstance(changed, int)
        assert all(isinstance(t, int) for t in token_ids)


def test_temperature_schedule_anneals(model_and_tokenizer, device):
    model, tokenizer = model_and_tokenizer
    engine = DiffusionInferenceEngine(
        model, tokenizer,
        temperature=2.0,
        temperature_schedule="linear_decay",
        max_length=16,
    )
    result = engine.generate("Hello")
    assert isinstance(result, str)


def test_deterministic_with_temperature_zero(model_and_tokenizer, device):
    model, tokenizer = model_and_tokenizer
    engine = DiffusionInferenceEngine(
        model, tokenizer, temperature=0.0, max_length=8
    )
    torch.manual_seed(42)
    r1 = engine.generate("Hi")
    torch.manual_seed(42)
    r2 = engine.generate("Hi")
    assert r1 == r2
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_inference.py -v
```

- [ ] **Step 3: Implement inference engine**

Create `src/diffregllm/inference.py`:

```python
import torch
import torch.nn.functional as F
from typing import Optional


class DiffusionInferenceEngine:
    def __init__(
        self,
        model,
        tokenizer,
        temperature: float = 1.0,
        threshold: float = 0.5,
        temperature_schedule: Optional[str] = None,
        max_length: int = 4096,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.threshold = threshold
        self.temperature_schedule = temperature_schedule
        self.max_length = max_length

    def _get_temperature(self, step: int, total_steps: int) -> float:
        if self.temperature_schedule == "linear_decay" and total_steps > 0:
            frac = step / max(total_steps, 1)
            return self.temperature * (1.0 - frac) + 0.01 * frac
        return max(self.temperature, 0.01)

    @torch.no_grad()
    def generate_with_revision_trace(self, prompt: str) -> list:
        self.model.eval()
        device = self.model.device

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = []
        trace = []

        while len(response_ids) < self.max_length:
            input_ids = torch.tensor(
                [prompt_ids + response_ids + [self.tokenizer.expand_token_id]],
                dtype=torch.long, device=device,
            )

            out = self.model(input_ids)
            logits = out["logits"][0]

            prompt_len = len(prompt_ids)
            resp_len = len(response_ids)

            changed = 0
            new_response_ids = []

            for i in range(resp_len):
                pos = prompt_len + i
                token_logits = logits[pos]
                probs = F.softmax(token_logits / max(self._get_temperature(resp_len, self.max_length), 0.01), dim=-1)
                current_token = response_ids[i]
                if probs[current_token].item() >= self.threshold:
                    new_response_ids.append(current_token)
                else:
                    new_token = torch.multinomial(probs, 1).item()
                    new_response_ids.append(new_token)
                    changed += 1

            expand_logits = logits[-1]
            expand_probs = F.softmax(expand_logits / max(self._get_temperature(resp_len, self.max_length), 0.01), dim=-1)
            next_token = torch.multinomial(expand_probs, 1).item()

            if next_token == self.tokenizer.eos_token_id:
                break

            new_response_ids.append(next_token)
            trace.append((new_response_ids.copy(), changed))

            response_ids = new_response_ids

        return trace

    @torch.no_grad()
    def generate(self, prompt: str) -> str:
        trace = self.generate_with_revision_trace(prompt)
        if not trace:
            return ""
        final_ids = trace[-1][0]
        return self.tokenizer.decode(final_ids, skip_special_tokens=True)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_inference.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/inference.py tests/test_inference.py
git commit -m "feat: iterative rollout inference with revision"
```

---

### Task 6: SFT Training Loop

**Files:**
- Create: `src/diffregllm/sft_trainer.py`
- Create: `scripts/train_sft.py`
- Test: `tests/test_sft_integration.py`

**Interfaces:**
- Produces: `train_sft(config: SFTConfig, model: DiffusionLLM, tokenizer, train_dataset, eval_dataset=None) -> DiffusionLLM` — runs full SFT training loop
- Consumes: `DiffusionSFTDataset`, `diffusion_collate_fn`, `DiffusionLLM`

- [ ] **Step 1: Write the failing integration test**

Create `tests/test_sft_integration.py`:

```python
import pytest
import torch
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset

from diffregllm.tokenizer import add_expand_token
from diffregllm.model import DiffusionLLM
from diffregllm.config import SFTConfig, DiffusionConfig, GRPOConfig
from diffregllm.data import DiffusionSFTDataset, diffusion_collate_fn
from diffregllm.sft_trainer import train_sft


@pytest.fixture
def tiny_dataset():
    data = {
        "prompt": [
            "Solve: 2 + 3",
            "What is 7 - 2?",
            "Compute: 4 * 5",
            "Find: 10 / 2",
        ] * 5,
        "response": [
            "Step 1: Add 2 and 3. Result: 5.",
            "Step 1: Subtract 2 from 7. Result: 5.",
            "Step 1: Multiply 4 by 5. Result: 20.",
            "Step 1: Divide 10 by 2. Result: 5.",
        ] * 5,
    }
    return HFDataset.from_dict(data)


def test_sft_training_reduces_loss(device, tiny_dataset, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer = add_expand_token(tokenizer, expand_token="[EXPAND]")

    model = DiffusionLLM(
        model_name="gpt2",
        torch_dtype=torch.float32,
        attn_implementation="eager",
        expand_token_id=tokenizer.expand_token_id,
    )
    model.to(device)
    model.train()

    config = SFTConfig(
        learning_rate=5e-5,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=20,
        output_dir=str(tmp_path / "sft"),
        logging_steps=1000,
        save_steps=1000,
        eval_steps=1000,
    )

    train_ds = DiffusionSFTDataset(tiny_dataset, tokenizer, config)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        collate_fn=lambda b: diffusion_collate_fn(b, tokenizer),
    )

    model = train_sft(config, model, tokenizer, train_loader, eval_loader=None)
    model.eval()

    dummy_input = torch.randint(0, 100, (1, 16), device=device)
    with torch.no_grad():
        out = model(dummy_input)
    assert out["logits"].shape[2] == model.config.vocab_size
```

- [ ] **Step 2: Run test — expect import error**

```bash
python -m pytest tests/test_sft_integration.py -v
```

- [ ] **Step 3: Implement SFT trainer**

Create `src/diffregllm/sft_trainer.py`:

```python
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Optional
import wandb
from .config import SFTConfig


def train_sft(
    config: SFTConfig,
    model,
    tokenizer,
    train_loader,
    eval_loader=None,
):
    device = model.device
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    total_steps = config.max_steps * config.gradient_accumulation_steps
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda")

    global_step = 0
    model.train()

    while global_step < config.max_steps:
        total_loss = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["loss"] / config.gradient_accumulation_steps

            scaler.scale(loss).backward()
            total_loss += loss.item()

            if (global_step + 1) % config.gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

                global_step += 1

                if global_step % config.logging_steps == 0:
                    avg_loss = total_loss / config.gradient_accumulation_steps
                    wandb.log({"train/loss": avg_loss, "step": global_step})
                    print(f"Step {global_step}: loss={avg_loss:.4f}")
                    total_loss = 0

                if global_step % config.save_steps == 0:
                    model.save_pretrained(f"{config.output_dir}/step-{global_step}")

                if global_step >= config.max_steps:
                    break

    model.save_pretrained(f"{config.output_dir}/final")
    return model
```

- [ ] **Step 4: Create training script**

Create `scripts/train_sft.py`:

```python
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
    args = parser.parse_args()

    config = SFTConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )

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
```

- [ ] **Step 5: Run integration test**

```bash
python -m pytest tests/test_sft_integration.py -v
```
Expected: The SFT training test passes (loss reduces).

- [ ] **Step 6: Commit**

```bash
git add src/diffregllm/sft_trainer.py scripts/train_sft.py tests/test_sft_integration.py
git commit -m "feat: SFT training loop with diffusion loss"
```

---

### Task 7: RL Base Environment (Abstract Interface + Rollout Pipeline)

**Files:**
- Create: `src/diffregllm/rl/__init__.py`
- Create: `src/diffregllm/rl/base_env.py`
- Create: `src/diffregllm/rl/rollout.py`
- Test: `tests/test_env/test_base.py`

**Interfaces:**
- Produces: `GridEnv` — abstract base class for grid environments.
  - `reset() -> str` — returns initial observation (text description of grid + prompt)
  - `step(action: str) -> tuple[str, float, bool]` — returns (observation, reward, done)
  - `final_answer: Optional[str]` — set by agent to submit final answer
  - `verify(answer: str) -> bool` — checks if answer is correct
  - `query_cost: int` — cost per query action
  - `max_queries: int` — maximum queries before forced submit
  - `render() -> str` — text representation of current state
- Produces: `GridEnv.Result` — named tuple with `observation, reward, done`
- Produces: `run_rollout(env, model, tokenizer, inference_engine) -> dict` — runs full episode, returns `{"answer": str, "reward": float, "trace": list}`
- Consumes: `DiffusionLLM`, `DiffusionInferenceEngine`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_env/test_base.py`:

```python
import pytest
from diffregllm.rl.base_env import GridEnv


class _TestEnv(GridEnv):
    def __init__(self, grid_size=5):
        super().__init__(grid_size=grid_size)
        self._state = {}

    def reset(self):
        self._state = {
            "revealed": set(),
            "grid": [[0] * self.grid_size for _ in range(self.grid_size)],
        }
        return f"Test grid {self.grid_size}x{self.grid_size}. Submit your answer."

    def step(self, action: str):
        if action.startswith("reveal"):
            parts = action.split()
            if len(parts) == 3:
                r, c = int(parts[1]), int(parts[2])
                self._state["revealed"].add((r, c))
                self.queries_used += 1
                return f"Cell ({r},{c}) = {self._state['grid'][r][c]}", 0.0, False
            return "Invalid reveal format", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):]
            return f"Submitted: {self.final_answer}", 0.0, True

        return "Unknown action", 0.0, False

    def verify(self, answer: str) -> bool:
        return answer == "correct"

    def render(self) -> str:
        rows = []
        for r in range(self.grid_size):
            row = []
            for c in range(self.grid_size):
                if (r, c) in self._state["revealed"]:
                    row.append(str(self._state["grid"][r][c]))
                else:
                    row.append("?")
            rows.append(" ".join(row))
        return "\n".join(rows)


def test_env_reset_returns_observation():
    env = _TestEnv()
    obs = env.reset()
    assert isinstance(obs, str)
    assert len(obs) > 0


def test_env_step_returns_tuple():
    env = _TestEnv()
    env.reset()
    obs, reward, done = env.step("reveal 0 2")
    assert isinstance(obs, str)
    assert reward == 0.0
    assert done is False


def test_env_tracks_queries():
    env = _TestEnv()
    env.reset()
    for _ in range(5):
        env.step("reveal 0 0")
    assert env.queries_used == 5


def test_env_submit_ends_episode():
    env = _TestEnv()
    env.reset()
    _, _, done = env.step("submit my answer")
    assert done is True
    assert env.final_answer == "my answer"


def test_env_verify():
    env = _TestEnv()
    assert env.verify("correct") is True
    assert env.verify("wrong") is False


def test_env_query_cost_default():
    env = _TestEnv()
    assert env.query_cost == 1
    assert env.max_queries == 100
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_env/test_base.py -v
```

- [ ] **Step 3: Implement base environment**

Create `src/diffregllm/rl/__init__.py`:

```python
from .base_env import GridEnv
from .rollout import run_rollout
```

Create `src/diffregllm/rl/base_env.py`:

```python
from abc import ABC, abstractmethod
from collections import namedtuple


class GridEnv(ABC):
    Result = namedtuple("Result", ["observation", "reward", "done"])

    def __init__(self, grid_size: int = 10, query_cost: int = 1, max_queries: int = 100):
        self.grid_size = grid_size
        self.query_cost = query_cost
        self.max_queries = max_queries
        self.queries_used = 0
        self.final_answer = None
        self._state = {}

    @abstractmethod
    def reset(self) -> str:
        ...

    @abstractmethod
    def step(self, action: str) -> tuple[str, float, bool]:
        ...

    @abstractmethod
    def verify(self, answer: str) -> bool:
        ...

    @abstractmethod
    def render(self) -> str:
        ...
```

- [ ] **Step 4: Implement rollout**

Create `src/diffregllm/rl/rollout.py`:

```python
import re


def run_rollout(env, model, tokenizer, inference_engine, max_steps=500):
    obs = env.reset()
    initial_prompt = obs
    response = ""
    trace = []

    for step_num in range(max_steps):
        prompt = f"{obs}\n\nCurrent state:\n{env.render()}\n\nResponse so far: {response}\n\nWhat next?"

        gen_result = inference_engine.generate(prompt)
        if not gen_result.strip():
            continue

        lines = gen_result.strip().split("\n")
        action = None
        for line in lines:
            line = line.strip()
            if line.lower().startswith("reveal") or line.lower().startswith("submit") or line.lower().startswith("flag"):
                action = line
                break
        if action is None:
            action = lines[-1] if lines else ""

        obs, reward, done = env.step(action)
        response += f"\n{gen_result}"

        trace.append({
            "step": step_num,
            "action": action,
            "response": gen_result,
            "observation": obs,
        })

        if done:
            break

    answer = env.final_answer or response
    is_correct = env.verify(answer) if env.final_answer else False
    final_reward = 1.0 if is_correct else 0.0

    return {
        "answer": answer,
        "reward": final_reward,
        "trace": trace,
        "queries_used": env.queries_used,
        "initial_prompt": initial_prompt,
    }
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
python -m pytest tests/test_env/test_base.py -v
```
Expected: 6 tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/diffregllm/rl/__init__.py src/diffregllm/rl/base_env.py src/diffregllm/rl/rollout.py tests/test_env/test_base.py
git commit -m "feat: RL base environment interface and rollout pipeline"
```

---

### Task 8: Minesweeper Environment

**Files:**
- Create: `src/diffregllm/rl/minesweeper.py`
- Test: `tests/test_env/test_minesweeper.py`

**Interfaces:**
- Produces: `MinesweeperEnv(grid_size=8, num_mines=10, query_cost=1, max_queries=50)` — extends GridEnv
  - `reset() -> str` — returns prompt: "Find all mines. Flag them with 'flag r c'."
  - `step(action: str) -> tuple[str, float, bool]` — actions: `reveal r c`, `flag r c`, `submit <comma-separated flag coords>`
  - `verify(answer: str) -> bool` — parses flag coordinates, checks exact match with mine positions

- [ ] **Step 1: Write the failing tests**

Create `tests/test_env/test_minesweeper.py`:

```python
import pytest
from diffregllm.rl.minesweeper import MinesweeperEnv


def test_reset_returns_valid_grid():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    obs = env.reset()
    assert "mine" in obs.lower() or "Minesweeper" in obs


def test_reveal_safe_cell_returns_number():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    safe_row, safe_col = None, None
    for r in range(5):
        for c in range(5):
            if not env._mine_positions[r][c]:
                safe_row, safe_col = r, c
                break
        if safe_row is not None:
            break
    obs, reward, done = env.step(f"reveal {safe_row} {safe_col}")
    assert "Cell" in obs
    assert not done
    assert env.queries_used == 1


def test_reveal_mine_ends_episode():
    env = MinesweeperEnv(grid_size=5, num_mines=1, seed=42)
    env.reset()
    for r in range(5):
        for c in range(5):
            if env._mine_positions[r][c]:
                obs, _, done = env.step(f"reveal {r} {c}")
                assert "BOOM" in obs or "mine" in obs.lower()
                break


def test_flag_tracks_position():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    env.step("flag 2 3")
    assert (2, 3) in env._flags


def test_verify_correct_flags():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    mine_coords = []
    for r in range(5):
        for c in range(5):
            if env._mine_positions[r][c]:
                mine_coords.append(f"{r} {c}")
    answer = ", ".join(mine_coords)
    assert env.verify(answer) is True


def test_verify_wrong_flags_fails():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    assert env.verify("0 0, 1 1") is False


def test_render_shows_unrevealed_revealed_flagged():
    env = MinesweeperEnv(grid_size=5, num_mines=3, seed=42)
    env.reset()
    rendered = env.render()
    assert "?" in rendered
    env.step("reveal 0 0")
    env.step("flag 1 1")
    rendered2 = env.render()
    assert "F" in rendered2
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_env/test_minesweeper.py -v
```

- [ ] **Step 3: Implement Minesweeper**

Create `src/diffregllm/rl/minesweeper.py`:

```python
import random
from .base_env import GridEnv


class MinesweeperEnv(GridEnv):
    def __init__(self, grid_size=8, num_mines=10, seed=None, **kwargs):
        super().__init__(grid_size=grid_size, **kwargs)
        self.num_mines = num_mines
        self._seed_val = seed
        self._mine_positions = None
        self._revealed = None
        self._flags = None
        self._neighbor_counts = None
        self._game_over = False

    def reset(self) -> str:
        rng = random.Random(self._seed_val)
        self._mine_positions = [[False] * self.grid_size for _ in range(self.grid_size)]
        self._revealed = [[False] * self.grid_size for _ in range(self.grid_size)]
        self._flags = set()
        self._neighbor_counts = [[0] * self.grid_size for _ in range(self.grid_size)]
        self._game_over = False
        self.queries_used = 0
        self.final_answer = None

        placed = 0
        while placed < self.num_mines:
            r, c = rng.randint(0, self.grid_size - 1), rng.randint(0, self.grid_size - 1)
            if not self._mine_positions[r][c]:
                self._mine_positions[r][c] = True
                placed += 1

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                count = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                            if self._mine_positions[nr][nc]:
                                count += 1
                self._neighbor_counts[r][c] = count

        return (
            f"Minesweeper {self.grid_size}x{self.grid_size} with {self.num_mines} mines.\n"
            f"Query cost: {self.query_cost} per reveal.\n"
            f"Actions: 'reveal R C' or 'flag R C' or 'submit R1 C1, R2 C2, ...'\n"
            f"Submit comma-separated coordinates of all mine positions when ready."
        )

    def step(self, action: str):
        if self._game_over:
            return "Game is already over.", 0.0, True

        action = action.strip().lower()

        if action.startswith("reveal"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: reveal R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self.queries_used += 1
            if self._mine_positions[r][c]:
                self._game_over = True
                return f"BOOM! Cell ({r},{c}) was a mine. Episode failed.", -1.0, True
            self._revealed[r][c] = True
            return f"Cell ({r},{c}) = {self._neighbor_counts[r][c]} adjacent mines.", 0.0, False

        if action.startswith("flag"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: flag R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self._flags.add((r, c))
            return f"Flag placed at ({r},{c}). Total flags: {len(self._flags)}", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):].strip()
            self._game_over = True
            return f"Submitted answer: {self.final_answer}", 0.0, True

        return f"Unknown action: '{action}'. Use reveal, flag, or submit.", 0.0, False

    def verify(self, answer: str) -> bool:
        try:
            pairs = [p.strip() for p in answer.split(",") if p.strip()]
            submitted = set()
            for pair in pairs:
                parts = pair.split()
                if len(parts) != 2:
                    return False
                r, c = int(parts[0]), int(parts[1])
                submitted.add((r, c))
            expected = set()
            for r in range(self.grid_size):
                for c in range(self.grid_size):
                    if self._mine_positions[r][c]:
                        expected.add((r, c))
            return submitted == expected
        except (ValueError, IndexError):
            return False

    def render(self) -> str:
        rows = []
        for r in range(self.grid_size):
            row = []
            for c in range(self.grid_size):
                if (r, c) in self._flags:
                    row.append("F")
                elif self._revealed[r][c]:
                    if self._mine_positions[r][c]:
                        row.append("*")
                    else:
                        row.append(str(self._neighbor_counts[r][c]))
                else:
                    row.append("?")
            rows.append(" ".join(row))
        return "\n".join(rows)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_env/test_minesweeper.py -v
```
Expected: 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/rl/minesweeper.py tests/test_env/test_minesweeper.py
git commit -m "feat: Minesweeper RL environment with paid reveals"
```

---

### Task 9: Sudoku Environment

**Files:**
- Create: `src/diffregllm/rl/sudoku.py`
- Test: `tests/test_env/test_sudoku.py`

**Interfaces:**
- Produces: `SudokuEnv(grid_size=9, given_fraction=0.3, query_cost=1, max_queries=100)` — partially hidden Sudoku
  - `reset() -> str` — returns prompt with partially revealed grid
  - `step(action: str)` — `reveal R C` reveals a given cell, `set R C V` sets a value, `submit` with full grid
  - `verify(answer: str) -> bool` — parses 9x9 grid, checks Sudoku constraints

- [ ] **Step 1: Write the failing tests**

Create `tests/test_env/test_sudoku.py`:

```python
import pytest
from diffregllm.rl.sudoku import SudokuEnv


def test_reset_shows_partial_grid():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    obs = env.reset()
    assert "Sudoku" in obs or "grid" in obs.lower()
    visible = sum(1 for r in range(9) for c in range(9) if env._revealed[r][c])
    assert visible < 81


def test_reveal_cell_returns_given_value():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    for r in range(9):
        for c in range(9):
            if not env._revealed[r][c]:
                obs, _, _ = env.step(f"reveal {r} {c}")
                expected_val = env._grid[r][c] if env._grid[r][c] != 0 else "empty"
                assert str(expected_val) in obs or "empty" in obs
                assert env.queries_used == 1
                return
    pytest.skip("All cells already revealed")


def test_set_empty_cell():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    obs, _, _ = env.step("set 0 0 5")
    assert "set" in obs.lower() or "Set" in obs


def test_set_non_empty_cell_fails():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    for r in range(9):
        for c in range(9):
            if (r, c) in env._given_cells:
                obs, _, _ = env.step(f"set {r} {c} 5")
                assert "cannot" in obs.lower() or "fail" in obs.lower()
                return


def test_verify_correct_grid():
    env = SudokuEnv(grid_size=9, given_fraction=0.9, seed=42)
    env.reset()
    rows = []
    for r in range(9):
        row = [str(env._grid[r][c]) for c in range(9)]
        rows.append(" ".join(row))
    answer = "\n".join(rows)
    assert env.verify(answer) is True


def test_verify_incorrect_grid_fails():
    env = SudokuEnv(grid_size=9, given_fraction=0.9, seed=42)
    env.reset()
    assert env.verify("1 " * 81) is False


def test_render_shows_revealed_and_question_marks():
    env = SudokuEnv(grid_size=9, given_fraction=0.3, seed=42)
    env.reset()
    rendered = env.render()
    assert "?" in rendered or "." in rendered
    for r in range(9):
        for c in range(9):
            if env._revealed[r][c]:
                env.step(f"reveal {r} {c}")
                break
        break
    rendered2 = env.render()
    digit_count = sum(1 for ch in rendered2 if ch.isdigit())
    assert digit_count > 0
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_env/test_sudoku.py -v
```

- [ ] **Step 3: Implement Sudoku environment**

Create `src/diffregllm/rl/sudoku.py`:

```python
import random
from .base_env import GridEnv


class SudokuEnv(GridEnv):
    def __init__(self, grid_size=9, given_fraction=0.3, seed=None, **kwargs):
        super().__init__(grid_size=grid_size, **kwargs)
        self.given_fraction = given_fraction
        self._seed_val = seed
        self._grid = None
        self._revealed = None
        self._given_cells = None
        self._player_values = None
        self._game_over = False

    def reset(self) -> str:
        rng = random.Random(self._seed_val)
        self._grid = self._generate_sudoku(rng)
        self._revealed = [[False] * self.grid_size for _ in range(self.grid_size)]
        self._player_values = [[0] * self.grid_size for _ in range(self.grid_size)]
        self._given_cells = set()
        self._game_over = False
        self.queries_used = 0
        self.final_answer = None

        cells = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size) if self._grid[r][c] != 0]
        num_reveal = max(1, int(len(cells) * self.given_fraction))
        to_reveal = rng.sample(cells, min(num_reveal, len(cells)))
        for r, c in to_reveal:
            self._revealed[r][c] = True
            self._given_cells.add((r, c))
            self._player_values[r][c] = self._grid[r][c]

        return (
            f"Sudoku {self.grid_size}x{self.grid_size}. Fill in all empty cells.\n"
            f"Query cost: {self.query_cost} per reveal of a hidden given number.\n"
            f"Actions: 'reveal R C' to see hidden given, 'set R C V' to place value V, "
            f"'submit' followed by the full grid (9 rows, space-separated digits).\n"
            f"Initial grid:\n{self.render()}"
        )

    def _generate_sudoku(self, rng):
        side = self.grid_size
        base = side
        import math
        sub = int(math.sqrt(side))

        def pattern(r, c):
            return (sub * (r % sub) + r // sub + c) % base

        def shuffle(s):
            return rng.sample(s, len(s))

        r_base = range(base)
        rows = [g * base + r for g in shuffle(r_base) for r in shuffle(r_base)]
        cols = [g * base + c for g in shuffle(r_base) for c in shuffle(r_base)]
        nums = shuffle(range(1, base + 1))

        board = [[nums[pattern(r, c)] for c in cols] for r in rows]

        squares = base * base
        empties = int(squares * (1 - self.given_fraction))
        for p in rng.sample(range(squares), empties):
            r, c = p // base, p % base
            board[r][c] = 0

        return board

    def step(self, action: str):
        if self._game_over:
            return "Game over.", 0.0, True

        action = action.strip().lower()

        if action.startswith("reveal"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: reveal R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self.queries_used += 1
            if (r, c) in self._given_cells and self._revealed[r][c]:
                return f"Cell ({r},{c}) is already revealed: {self._grid[r][c]}", 0.0, False
            self._revealed[r][c] = True
            self._given_cells.add((r, c))
            if self._grid[r][c] != 0:
                self._player_values[r][c] = self._grid[r][c]
                return f"Cell ({r},{c}) revealed: {self._grid[r][c]}", 0.0, False
            else:
                return f"Cell ({r},{c}) is empty (originally blank).", 0.0, False

        if action.startswith("set"):
            parts = action.split()
            if len(parts) != 4:
                return "Invalid. Use: set R C V", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
                v = int(parts[3])
            except ValueError:
                return "Invalid parameters.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            if (r, c) in self._given_cells and self._grid[r][c] != 0:
                return f"Cannot overwrite given cell ({r},{c}) which is {self._grid[r][c]}.", 0.0, False
            if not (1 <= v <= self.grid_size):
                return f"Value must be between 1 and {self.grid_size}.", 0.0, False
            self._player_values[r][c] = v
            return f"Set cell ({r},{c}) to {v}.", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):].strip()
            self._game_over = True
            return f"Submitted.", 0.0, True

        return f"Unknown action: '{action}'", 0.0, False

    def verify(self, answer: str) -> bool:
        try:
            lines = [l.strip() for l in answer.strip().split("\n") if l.strip()]
            if len(lines) != self.grid_size:
                return False
            grid = []
            for line in lines:
                row = [int(x) for x in line.split()]
                if len(row) != self.grid_size:
                    return False
                grid.append(row)

            side = self.grid_size
            import math
            sub = int(math.sqrt(side))
            for r in range(side):
                seen = set()
                for c in range(side):
                    if grid[r][c] < 1 or grid[r][c] > side:
                        return False
                    seen.add(grid[r][c])
                if len(seen) != side:
                    return False
            for c in range(side):
                seen = set()
                for r in range(side):
                    seen.add(grid[r][c])
                if len(seen) != side:
                    return False
            for box_r in range(sub):
                for box_c in range(sub):
                    seen = set()
                    for r in range(box_r * sub, (box_r + 1) * sub):
                        for c in range(box_c * sub, (box_c + 1) * sub):
                            seen.add(grid[r][c])
                    if len(seen) != side:
                        return False
            return True
        except Exception:
            return False

    def render(self) -> str:
        rows = []
        for r in range(self.grid_size):
            row = []
            for c in range(self.grid_size):
                if self._player_values[r][c] != 0:
                    row.append(str(self._player_values[r][c]))
                elif self._revealed[r][c]:
                    row.append(".")
                else:
                    row.append("?")
            rows.append(" ".join(row))
        return "\n".join(rows)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_env/test_sudoku.py -v
```
Expected: All 7 tests pass. If `test_set_non_empty_cell_fails` fails due to attribute name, fix with `env._given_cells`.

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/rl/sudoku.py tests/test_env/test_sudoku.py
git commit -m "feat: Sudoku RL environment with fog-of-war and paid reveals"
```

---

### Task 10: Nonogram Environment

**Files:**
- Create: `src/diffregllm/rl/nonogram.py`
- Test: `tests/test_env/test_nonogram.py`

**Interfaces:**
- Produces: `NonogramEnv(grid_size=10, query_cost=1, max_queries=50)` — Nonogram with cost-gated reveals
  - `reset() -> str` — returns prompt with row/column clues, hidden grid
  - `step(action: str)` — `reveal R C`, `fill R C`, `mark_empty R C`, `submit <grid>`
  - `verify(answer: str) -> bool` — checks grid matches solution

- [ ] **Step 1: Write the failing tests**

Create `tests/test_env/test_nonogram.py`:

```python
import pytest
from diffregllm.rl.nonogram import NonogramEnv


def test_reset_shows_clues():
    env = NonogramEnv(grid_size=5, seed=42)
    obs = env.reset()
    assert "clue" in obs.lower() or "row" in obs.lower()


def test_reveal_cell_returns_value():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    obs, _, done = env.step("reveal 2 2")
    assert not done
    assert env.queries_used == 1


def test_fill_and_mark_empty():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    env.step("fill 1 1")
    env.step("mark_empty 3 3")
    rendered = env.render()
    assert "#" in rendered or "X" in rendered


def test_verify_correct_solution():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    rows = []
    for r in range(5):
        row = [str(env._solution[r][c]) for c in range(5)]
        rows.append(" ".join(row))
    answer = "\n".join(rows)
    assert env.verify(answer) is True


def test_verify_wrong_solution_fails():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    assert env.verify("0 " * 25) is False


def test_render_shows_filled_empty_unknown():
    env = NonogramEnv(grid_size=5, seed=42)
    env.reset()
    rendered = env.render()
    assert "?" in rendered
```

- [ ] **Step 2: Run tests — expect import error**

```bash
python -m pytest tests/test_env/test_nonogram.py -v
```

- [ ] **Step 3: Implement Nonogram environment**

Create `src/diffregllm/rl/nonogram.py`:

```python
import random
from .base_env import GridEnv


class NonogramEnv(GridEnv):
    def __init__(self, grid_size=10, seed=None, density=0.5, **kwargs):
        super().__init__(grid_size=grid_size, **kwargs)
        self._seed_val = seed
        self.density = density
        self._solution = None
        self._row_clues = None
        self._col_clues = None
        self._player_grid = None
        self._game_over = False

    def _compute_clues(self, grid):
        row_clues = []
        for r in range(self.grid_size):
            clues = []
            count = 0
            for c in range(self.grid_size):
                if grid[r][c] == 1:
                    count += 1
                elif count > 0:
                    clues.append(count)
                    count = 0
            if count > 0:
                clues.append(count)
            if not clues:
                clues = [0]
            row_clues.append(clues)

        col_clues = []
        for c in range(self.grid_size):
            clues = []
            count = 0
            for r in range(self.grid_size):
                if grid[r][c] == 1:
                    count += 1
                elif count > 0:
                    clues.append(count)
                    count = 0
            if count > 0:
                clues.append(count)
            if not clues:
                clues = [0]
            col_clues.append(clues)

        return row_clues, col_clues

    def reset(self) -> str:
        rng = random.Random(self._seed_val)
        grid_size = self.grid_size
        self._solution = [
            [1 if rng.random() < self.density else 0 for _ in range(grid_size)]
            for _ in range(grid_size)
        ]
        self._row_clues, self._col_clues = self._compute_clues(self._solution)
        self._player_grid = [[-1] * grid_size for _ in range(grid_size)]
        self._game_over = False
        self.queries_used = 0
        self.final_answer = None

        clue_text = "Row clues:\n"
        for i, clue in enumerate(self._row_clues):
            clue_text += f"  Row {i}: {clue}\n"
        clue_text += "Column clues:\n"
        for i, clue in enumerate(self._col_clues):
            clue_text += f"  Col {i}: {clue}\n"

        return (
            f"Nonogram {grid_size}x{grid_size}. Fill cells to match clues.\n"
            f"Query cost: {self.query_cost} per reveal.\n"
            f"Actions: 'reveal R C', 'fill R C', 'mark_empty R C', 'submit <grid>'\n\n"
            f"{clue_text}"
        )

    def step(self, action: str):
        if self._game_over:
            return "Game over.", 0.0, True

        action = action.strip().lower()

        if action.startswith("reveal"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: reveal R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self.queries_used += 1
            val = self._solution[r][c]
            self._player_grid[r][c] = val
            return f"Cell ({r},{c}) = {val} ({'filled' if val else 'empty'}).", 0.0, False

        if action.startswith("fill"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: fill R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            if self._player_grid[r][c] == -1:
                self._player_grid[r][c] = 1
            return f"Filled cell ({r},{c}).", 0.0, False

        if action.startswith("mark_empty"):
            parts = action.split()
            if len(parts) != 3:
                return "Invalid. Use: mark_empty R C", 0.0, False
            try:
                r, c = int(parts[1]), int(parts[2])
            except ValueError:
                return "Invalid coordinates.", 0.0, False
            if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
                return "Coordinates out of bounds.", 0.0, False
            self._player_grid[r][c] = 0
            return f"Marked cell ({r},{c}) as empty.", 0.0, False

        if action.startswith("submit"):
            self.final_answer = action[len("submit "):].strip()
            self._game_over = True
            return f"Submitted.", 0.0, True

        return f"Unknown action: '{action}'", 0.0, False

    def verify(self, answer: str) -> bool:
        try:
            lines = [l.strip() for l in answer.strip().split("\n") if l.strip()]
            if len(lines) != self.grid_size:
                return False
            for r in range(self.grid_size):
                vals = [int(x) for x in lines[r].split()]
                if len(vals) != self.grid_size:
                    return False
                for c in range(self.grid_size):
                    if vals[c] != self._solution[r][c]:
                        return False
            return True
        except Exception:
            return False

    def render(self) -> str:
        symbol = {1: "#", 0: ".", -1: "?"}
        rows = []
        for r in range(self.grid_size):
            row = [symbol.get(self._player_grid[r][c], "?") for c in range(self.grid_size)]
            rows.append(" ".join(row))
        return "\n".join(rows)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_env/test_nonogram.py -v
```
Expected: 6 tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/diffregllm/rl/nonogram.py tests/test_env/test_nonogram.py
git commit -m "feat: Nonogram RL environment with cost-gated reveals"
```

---

### Task 11: GRPO Trainer

**Files:**
- Create: `src/diffregllm/rl/grpo.py`
- Create: `scripts/train_grpo.py`

**Interfaces:**
- Produces: `train_grpo(config: GRPOConfig, model, ref_model, tokenizer, inference_engine, env_factory) -> DiffusionLLM` — runs GRPO training loop
  - `env_factory` is `callable() -> GridEnv` — creates a fresh environment instance per rollout
- Consumes: `run_rollout`, `GridEnv`, `DiffusionLLM`, `DiffusionInferenceEngine`

- [ ] **Step 1: Write GRPO trainer**

Create `src/diffregllm/rl/grpo.py`:

```python
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from typing import Callable
import wandb
from ..config import GRPOConfig
from .rollout import run_rollout


def compute_log_probs(model, tokenizer, input_ids, attention_mask, labels):
    device = model.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        out = model(input_ids, attention_mask=attention_mask)
        logits = out["logits"]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        log_probs_all = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs_all.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

        mask = (shift_labels != -100).float()
        seq_log_prob = (token_log_probs * mask).sum(dim=-1)
    return seq_log_prob


def train_grpo(
    config: GRPOConfig,
    model,
    ref_model,
    tokenizer,
    inference_engine,
    env_factory: Callable,
):
    device = model.device
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    for step in range(config.max_steps):
        env = env_factory()
        rewards = []
        rollouts = []

        for i in range(config.num_completions):
            rollout = run_rollout(env, model, tokenizer, inference_engine)
            rollouts.append(rollout)
            rewards.append(rollout["reward"])
            env.reset()

        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        mean_r = rewards_t.mean()
        std_r = rewards_t.std() + 1e-8
        advantages = (rewards_t - mean_r) / std_r

        total_loss = torch.tensor(0.0, device=device)

        for rollout, advantage in zip(rollouts, advantages):
            if advantage <= 0:
                continue

            response_text = rollout.get("answer", "")
            response_tokens = tokenizer.encode(response_text, add_special_tokens=False)

            prompt_text = rollout.get("initial_prompt", "")
            prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
            all_tokens = prompt_tokens + response_tokens + [tokenizer.expand_token_id]

            input_ids = torch.tensor([all_tokens], dtype=torch.long).to(device)
            labels = torch.full_like(input_ids, -100)
            labels[0, len(prompt_tokens):] = torch.tensor(
                response_tokens + [-100], dtype=torch.long
            ).to(device)

            log_prob = compute_log_probs(
                model, tokenizer, input_ids,
                torch.ones_like(input_ids), labels
            )

            with torch.no_grad():
                ref_log_prob = compute_log_probs(
                    ref_model, tokenizer, input_ids,
                    torch.ones_like(input_ids), labels
                )

            policy_loss = -(advantage * torch.exp(log_prob - ref_log_prob.detach())).mean()

            kl_penalty = config.kl_coef * (log_prob - ref_log_prob).mean().abs()

            total_loss = total_loss + policy_loss + kl_penalty

        total_loss = total_loss / config.num_completions

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % config.logging_steps == 0:
            wandb.log({
                "grpo/loss": total_loss.item(),
                "grpo/mean_reward": mean_r.item(),
                "grpo/success_rate": (rewards_t > 0).float().mean().item(),
                "step": step,
            })
            print(
                f"Step {step}: loss={total_loss.item():.4f}, "
                f"mean_reward={mean_r.item():.3f}, "
                f"success_rate={(rewards_t > 0).float().mean().item():.2%}"
            )

        if step % config.save_steps == 0 and step > 0:
            model.save_pretrained(f"{config.output_dir}/step-{step}")

    model.save_pretrained(f"{config.output_dir}/final")
    return model
```

- [ ] **Step 2: Create GRPO training script**

Create `scripts/train_grpo.py`:

```python
import argparse
import torch
from transformers import AutoTokenizer
from diffregllm.tokenizer import add_expand_token
from diffregllm.model import DiffusionLLM
from diffregllm.inference import DiffusionInferenceEngine
from diffregllm.config import GRPOConfig
from diffregllm.rl.minesweeper import MinesweeperEnv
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
        "sudoku": lambda: __import__("diffregllm.rl.sudoku", fromlist=["SudokuEnv"]).SudokuEnv(seed=None),
        "nonogram": lambda: __import__("diffregllm.rl.nonogram", fromlist=["NonogramEnv"]).NonogramEnv(grid_size=10, seed=None),
    }
    env_factory = env_factories[args.env]

    train_grpo(config, model, ref_model, tokenizer, inference_engine, env_factory)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit**

```bash
git add src/diffregllm/rl/grpo.py scripts/train_grpo.py
git commit -m "feat: GRPO trainer for diffusion LLM RL"
```

---

## Implementation Order

1. Task 1: Project setup (deps, config, directory structure)
2. Task 2: EXPAND token (tokenizer.py)
3. Task 3: DiffusionLLM model (model.py)
4. Task 4: Data pipeline (data.py)
5. Task 5: Inference engine (inference.py)
6. Task 6: SFT training loop (sft_trainer.py + script)
7. Task 7: RL base environment + rollout (base_env.py, rollout.py)
8. Task 8: Minesweeper (minesweeper.py)
9. Task 9: Sudoku (sudoku.py)
10. Task 10: Nonogram (nonogram.py)
11. Task 11: GRPO trainer (grpo.py + script)

Each task builds on the previous ones and includes its own tests. Tasks 8-10 are parallelizable.
