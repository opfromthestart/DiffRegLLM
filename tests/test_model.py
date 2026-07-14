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
    assert out["logits"].shape == (batch_size, seq_len, model.base_model.config.vocab_size)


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

    base = model.get_base_model()
    from transformers import AutoModelForCausalLM
    causal_model = AutoModelForCausalLM.from_pretrained(
        "gpt2", torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    model.base_model.resize_token_embeddings(len(seq[0]) + 1000)
    causal_model.resize_token_embeddings(len(seq[0]) + 1000)
    with torch.no_grad():
        out_bidir = model(seq)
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
    assert out["logits"].shape == (1, 512, model.base_model.config.vocab_size)
