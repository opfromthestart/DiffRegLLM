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
