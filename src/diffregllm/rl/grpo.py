import torch
import torch.nn.functional as F
from torch.optim import AdamW
from typing import Callable
from ..config import GRPOConfig
from .rollout import run_rollout


def compute_log_probs(model, tokenizer, input_ids, attention_mask, labels):
    device = model.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    labels = labels.to(device)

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

    model.train()
    ref_model.eval()

    for step in range(config.max_steps):
        env = env_factory()
        rewards = []
        rollouts = []

        for i in range(config.num_completions):
            rollout = run_rollout(env, inference_engine)
            rollouts.append(rollout)
            rewards.append(rollout["reward"])
            env.reset()

        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        mean_r = rewards_t.mean()
        std_r = rewards_t.std() + 1e-8
        advantages = (rewards_t - mean_r) / std_r

        positive_mask = advantages > 0
        if not positive_mask.any():
            if step % config.logging_steps == 0:
                print(
                    f"Step {step}: no positive advantages, "
                    f"mean_reward={mean_r.item():.3f}"
                )
            continue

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
            try:
                import wandb
                wandb.log({
                    "grpo/loss": total_loss.item(),
                    "grpo/mean_reward": mean_r.item(),
                    "grpo/success_rate": (rewards_t > 0).float().mean().item(),
                    "step": step,
                })
            except Exception:
                pass
            print(
                f"Step {step}: loss={total_loss.item():.4f}, "
                f"mean_reward={mean_r.item():.3f}, "
                f"success_rate={(rewards_t > 0).float().mean().item():.2%}"
            )

        if step % config.save_steps == 0 and step > 0:
            model.save_pretrained(f"{config.output_dir}/step-{step}")

    model.save_pretrained(f"{config.output_dir}/final")
    return model
