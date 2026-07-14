import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Optional
import os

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
    scheduler = CosineAnnealingLR(optimizer, T_max=config.max_steps)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    global_step = 0
    step_loss = 0.0
    accumulation_step = 0
    G = config.gradient_accumulation_steps
    model.train()

    while global_step < config.max_steps:
        for batch in train_loader:
            if global_step >= config.max_steps:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out["loss"] / G
                scaler.scale(loss).backward()
            else:
                out = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["loss"] / G
                loss.backward()

            step_loss += loss.item()
            accumulation_step += 1

            if accumulation_step % G == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % config.logging_steps == 0:
                    avg_loss = step_loss / G
                    try:
                        import wandb
                        wandb.log({"train/loss": avg_loss, "step": global_step})
                    except Exception:
                        pass
                    step_loss = 0.0

                if global_step % config.save_steps == 0:
                    os.makedirs(config.output_dir, exist_ok=True)
                    model.save_pretrained(
                        os.path.join(config.output_dir, f"step-{global_step}")
                    )

                if global_step >= config.max_steps:
                    break

    os.makedirs(config.output_dir, exist_ok=True)
    model.save_pretrained(os.path.join(config.output_dir, "final"))
    return model
