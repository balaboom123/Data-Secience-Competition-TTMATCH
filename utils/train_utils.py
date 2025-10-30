from typing import Dict, Tuple
import torch
from torch.utils.data import DataLoader

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.sum=0.0; self.cnt=0
    def update(self, v, n=1): self.sum+=float(v)*n; self.cnt+=n
    @property
    def avg(self): return (self.sum/self.cnt) if self.cnt>0 else 0.0

def make_scheduler(optimizer, cfg):
    if cfg["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=cfg["end_lr"])
    if cfg["scheduler"] == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg["lr"], total_steps=None, epochs=cfg["epochs"], steps_per_epoch=1
        )
    return None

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
