"""Training helpers shared by the tasks."""
import os
import shutil

import torch


def to_device(batch, device):
    if isinstance(batch, list):
        return [to_device(b, device) for b in batch]
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch.to(device, non_blocking=True) if torch.is_tensor(batch) else batch


def build_optimizer(cfg, model):
    """AdamW with two lr groups (backbone / heads); no weight decay on biases and norm/1-d params."""
    encoder_ids = {id(p) for p in model.encoder_parameters()}
    groups = {(enc, decay): [] for enc in (True, False) for decay in (True, False)}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups[(id(p) in encoder_ids, not (p.ndim <= 1 or name.endswith(".bias")))].append(p)
    param_groups = [
        {"params": params, "lr": cfg.encoder_lr if enc else cfg.lr, "weight_decay": cfg.weight_decay if decay else 0.0}
        for (enc, decay), params in groups.items() if params
    ]
    return torch.optim.AdamW(param_groups, betas=tuple(cfg.betas))


def latest_checkpoint(ckpt_dir):
    """Name of the newest `checkpoint_<epoch>` directory in ckpt_dir, or None."""
    if not os.path.isdir(ckpt_dir):
        return None
    ckpts = sorted((d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint_")), key=lambda d: int(d.split("_")[1]))
    return ckpts[-1] if ckpts else None


def prune_checkpoints(ckpt_dir, keep):
    """Delete all but the `keep` newest `checkpoint_<epoch>` directories."""
    ckpts = sorted((d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint_")), key=lambda d: int(d.split("_")[1]))
    for old in ckpts[:-keep]:
        shutil.rmtree(os.path.join(ckpt_dir, old), ignore_errors=True)
