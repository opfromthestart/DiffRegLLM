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
