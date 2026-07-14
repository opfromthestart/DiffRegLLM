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
