"""Common training utilities (optim + scheduler + AMP)."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    name = cfg.get("name", "adamw").lower()
    lr = float(cfg["lr"])
    wd = float(cfg.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"unknown optimizer {name}")


def build_scheduler(opt: torch.optim.Optimizer, cfg: dict, total_steps: int):
    name = cfg.get("name", "cosine").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    raise ValueError(f"unknown scheduler {name}")


@contextmanager
def autocast_bf16(enabled: bool = True):
    if enabled and torch.cuda.is_available():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yield
    else:
        yield


def save_checkpoint(model: torch.nn.Module, path: str | Path, extras: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict()}
    if extras:
        payload.update(extras)
    torch.save(payload, path)


def load_checkpoint(model: torch.nn.Module, path: str | Path, strict: bool = True) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=strict)
    return ckpt
