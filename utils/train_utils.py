from typing import Dict, Tuple
import torch
from torch.utils.data import DataLoader
import csv
import os

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.sum=0.0; self.cnt=0
    def update(self, v, n=1): self.sum+=float(v)*n; self.cnt+=n
    @property
    def avg(self): return (self.sum/self.cnt) if self.cnt>0 else 0.0

class MetricsLogger:
    """Logs training and validation metrics to a CSV file."""
    def __init__(self, log_path: str):
        self.log_path = log_path
        self.fieldnames = [
            "epoch", "lr",
            "train_loss", "train_loss_action", "train_loss_point", "train_loss_server",
            "val_f1_action", "val_f1_point", "val_auc_server", "val_score_combined"
        ]
        # Create file and write header
        with open(self.log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def log(self, metrics: Dict):
        """Append metrics for one epoch."""
        with open(self.log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics)

def make_scheduler(optimizer, cfg, steps_per_epoch=None):
    """
    Create learning rate scheduler with optional warmup.

    Args:
        optimizer: PyTorch optimizer
        cfg: Training config dict with keys:
            - scheduler: "cosine"|"onecycle"|"none"
            - warmup_epochs: Number of warmup epochs (can be fractional)
            - epochs: Total training epochs
            - end_lr: Minimum learning rate for cosine scheduler
            - lr: Initial/max learning rate
        steps_per_epoch: Number of batches per epoch (required for per-step warmup)

    Returns:
        Scheduler or None
    """
    warmup_epochs = cfg.get("warmup_epochs", 0)
    total_epochs = cfg["epochs"]

    # No scheduler requested
    if cfg["scheduler"] == "none":
        return None

    # OneCycle already has built-in warmup
    if cfg["scheduler"] == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg["lr"], total_steps=None,
            epochs=total_epochs, steps_per_epoch=1
        )

    # Build main scheduler
    main_scheduler = None
    if cfg["scheduler"] == "cosine":
        # Cosine annealing for remaining epochs after warmup
        T_max = max(1, total_epochs - warmup_epochs)
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=cfg.get("end_lr", 0)
        )

    # No warmup needed
    if warmup_epochs <= 0 or main_scheduler is None:
        return main_scheduler

    # Create warmup scheduler
    # LinearLR starts from start_factor * base_lr and linearly increases to base_lr
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,  # Start from 10% of base lr
        end_factor=1.0,     # End at 100% of base lr
        total_iters=warmup_epochs
    )

    # Concatenate warmup + main scheduler
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_epochs]
    )

    return scheduler

def move_batch(batch, device):
    x_num, x_cat, attention_mask, y = batch
    if x_num is not None: x_num = x_num.to(device)
    if x_cat is not None: x_cat = x_cat.to(device)
    attention_mask = attention_mask.to(device) if attention_mask is not None else None
    y = {k: v.to(device) for k, v in y.items()}
    return x_num, x_cat, attention_mask, y

def train_one_epoch(model, loss_fn, loader: DataLoader, optimizer, device, grad_clip=1.0):
    model.train()
    meters = {"loss":AverageMeter(), "la":AverageMeter(), "lp":AverageMeter(), "ls":AverageMeter()}
    for batch in loader:
        x_num, x_cat, attention_mask, y = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x_num, x_cat, attention_mask)
        losses = loss_fn(out, y)

        losses["loss"].backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = y["y_action"].size(0)
        meters["loss"].update(losses["loss"].item(), bs)
        meters["la"].update(losses["loss_action"].item(), bs)
        meters["lp"].update(losses["loss_point"].item(), bs)
        meters["ls"].update(losses["loss_server"].item(), bs)

    return {k: m.avg for k, m in meters.items()}
