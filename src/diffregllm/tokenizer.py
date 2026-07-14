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
