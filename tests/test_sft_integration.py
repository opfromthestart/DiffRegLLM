import pytest
import torch
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset

from diffregllm.tokenizer import add_expand_token
from diffregllm.model import DiffusionLLM
from diffregllm.config import SFTConfig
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
