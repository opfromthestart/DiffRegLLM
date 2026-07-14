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

        if expand_token_id is not None and expand_token_id >= self.config.vocab_size:
            self.base_model.resize_token_embeddings(expand_token_id + 1)
            self.config.vocab_size = expand_token_id + 1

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

    def _get_transformer(self):
        for name in ("model", "transformer", "gpt_neox", "decoder"):
            if hasattr(self.base_model, name):
                return getattr(self.base_model, name)
        raise AttributeError(
            f"Cannot find transformer backbone in {type(self.base_model).__name__}"
        )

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

        transformer = self._get_transformer()
        outputs = transformer(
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
        expand_token_id = instance._expand_token_id
        if expand_token_id is not None and expand_token_id >= instance.config.vocab_size:
            instance.base_model.resize_token_embeddings(expand_token_id + 1)
            instance.config.vocab_size = expand_token_id + 1
        instance._model_device = None
        return instance

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.train(mode)
        return self

    def eval(self):
        return self.train(False)
