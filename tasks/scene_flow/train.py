"""Train the 3D motion head on top of the OpenVGL backbone (backbone fine-tuned with a smaller learning
rate) on PointOdyssey.

    accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 1 -m tasks.scene_flow.train \
        data_root=/path/to/PointOdyssey backbone_ckpt=weights/pretrained.safetensors

Targets are expressed in the query camera and divided by the clip's scene scale (mean distance of the
valid ground-truth points to the query camera), so the model predicts motion in units of the scene
scale. Checkpoints (accelerate state) go to <output_dir>/ckpts/checkpoint_<epoch>; a run restarts
from the latest one automatically.
"""
import datetime
import json
import math
import os
import time

import hydra
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, gather_object, set_seed
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from dataloader import _collate_skip_failed, build_train_dataloader
from openvgl.utils.geometry import se3_inverse
from tasks.common import build_optimizer, latest_checkpoint, prune_checkpoints, to_device

from .loss import MotionLoss
from .metrics import MotionMetrics
from .model import SceneFlowModel


def motion_targets(views):
    """Collated views -> images (B, N, 3, H, W), targets dp (B, N, H, W, 3) in units of the scene scale,
    valid query pixels (B, H, W), query index (B,) and scene scale (B,) in metres per unit."""
    imgs = torch.stack([v["img"] for v in views], dim=1)
    dp = torch.nan_to_num(torch.stack([v["dp_gt"] for v in views], dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid = views[0]["dp_valid"].bool()
    q = torch.as_tensor(views[0]["query_idx"], device=dp.device).long().reshape(-1)

    # scene scale: mean distance to the query camera of the valid ground-truth points of all frames
    pts = torch.stack([v["pts3d"] for v in views], dim=1).float()            # (B, N, H, W, 3) world
    mask = torch.stack([v["valid_mask"] for v in views], dim=1).bool()
    c2w = torch.stack([v["camera_pose"] for v in views], dim=1).float()
    w2c_q = se3_inverse(c2w[torch.arange(len(q), device=q.device), q])        # (B, 4, 4)
    dist = (torch.einsum("bij,bnhwj->bnhwi", w2c_q[:, :3, :3], pts) + w2c_q[:, None, None, None, :3, 3]).norm(dim=-1)
    scale = ((dist * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp(min=1)).clamp(min=1e-3)
    return imgs, dp / scale.view(-1, 1, 1, 1, 1), valid, q, scale


class SeededClips(Dataset):
    """`num_clips` clips of `dataset`; clip i is drawn with an rng seeded by seed + i (reproducible)."""

    def __init__(self, dataset, num_clips, seed=0):
        self.dataset, self.num_clips, self.seed = dataset, num_clips, seed

    def __len__(self):
        return self.num_clips

    def __getitem__(self, i):
        self.dataset._rng = np.random.default_rng(self.seed + i)
        try:
            return self.dataset[int(self.dataset._rng.integers(len(self.dataset)))]
        except Exception:
            return None


@torch.no_grad()
def validate(model, loader, loss_fn, accelerator):
    model.eval()
    metrics, loss_sum, cnt = MotionMetrics(), 0.0, 0
    for views in loader:
        if views is None:
            continue
        imgs, dp, valid, q, scale = motion_targets(to_device(views, accelerator.device))
        with accelerator.autocast():
            pred = model(imgs, query_idx=q)
        loss_sum += loss_fn(pred, dp, valid, sparse=False)[0].item()
        cnt += 1
        metrics.update(pred["motion"], dp, valid, scale)
    states = gather_object([(metrics.state(), loss_sum, cnt)])
    out = MotionMetrics.merge([s for s, _, _ in states]).compute()
    out["loss"] = sum(l for _, l, _ in states) / max(sum(c for _, _, c in states), 1)
    model.train()
    return out


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def main(cfg):
    ckpt_dir = os.path.join(cfg.output_dir, "ckpts")
    accelerator = Accelerator(
        mixed_precision=cfg.train.mixed_precision,
        log_with="wandb" if cfg.train.use_wandb else None,
        step_scheduler_with_optimizer=False,
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=cfg.train.find_unused_parameters),
            InitProcessGroupKwargs(timeout=datetime.timedelta(minutes=60)),
        ],
    )
    set_seed(cfg.seed, device_specific=True)
    log = accelerator.print
    if accelerator.is_main_process:
        os.makedirs(ckpt_dir, exist_ok=True)
        log(OmegaConf.to_yaml(cfg))
    if cfg.train.use_wandb:
        accelerator.init_trackers(cfg.name, config=OmegaConf.to_container(cfg, resolve=True))

    # model, loss, optimizer (constant learning rate)
    model = SceneFlowModel(**cfg.model, backbone_ckpt=cfg.backbone_ckpt)
    loss_fn = MotionLoss(**cfg.loss)
    optimizer = build_optimizer(cfg.train.optimizer, model)

    # data (the train loader shards samples over ranks itself, so it is not passed to accelerate)
    train_loader = build_train_dataloader(cfg, accelerator.process_index, accelerator.num_processes)
    val_clips = SeededClips(instantiate(cfg.val_dataset), cfg.train.val_clips)
    val_indices = list(range(len(val_clips)))[accelerator.process_index::accelerator.num_processes]
    val_loader = DataLoader(torch.utils.data.Subset(val_clips, val_indices), batch_size=1, num_workers=4,
                            collate_fn=_collate_skip_failed)

    model, optimizer = accelerator.prepare(model, optimizer)

    start_epoch = 0
    last = latest_checkpoint(ckpt_dir)
    if last:
        log(f"Resuming from {last}")
        accelerator.load_state(os.path.join(ckpt_dir, last))
        start_epoch = int(last.split("_")[1]) + 1

    model.train()
    start_time = time.time()
    for epoch in range(start_epoch, cfg.train.num_epoch):
        train_loader.dataset.set_epoch(epoch, base_seed=cfg.train.base_seed)
        train_loader.batch_sampler.set_epoch(epoch, base_seed=cfg.train.base_seed)

        sums, t0 = {}, time.time()
        for it, views in enumerate(train_loader):
            if it >= cfg.train.iters_per_epoch:
                break
            step = epoch * cfg.train.iters_per_epoch + it
            imgs, dp, valid, q, _ = motion_targets(to_device(views, accelerator.device))
            with accelerator.autocast():
                pred = model(imgs, query_idx=q)
            loss, details = loss_fn(pred, dp, valid)
            if loss > cfg.train.clip_loss:
                loss = loss * 0.0
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()
            optimizer.zero_grad()

            stats = {"loss": loss.detach(), **details}
            stats = {k: accelerator.gather(v.reshape(1)).mean().item() for k, v in stats.items()}
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v
            if (it + 1) % cfg.train.print_freq == 0:
                avg = " ".join(f"{k} {v:.4f} ({sums[k] / (it + 1):.4f})" for k, v in stats.items())
                log(f"epoch {epoch} [{it + 1}/{cfg.train.iters_per_epoch}] {avg} grad_norm {float(grad_norm):.3f} "
                    f"{(time.time() - t0) / (it + 1):.2f}s/it", flush=True)
                accelerator.log({f"train/{k}": v for k, v in stats.items()}, step=step)

        val = validate(model, val_loader, loss_fn, accelerator)
        log(f"epoch {epoch} validation ({val['num_clips']} clips): "
            + " ".join(f"{k} {v:.4f}" for k, v in val.items() if k != "num_clips"), flush=True)
        accelerator.log({f"val/{k}": v for k, v in val.items()}, step=(epoch + 1) * cfg.train.iters_per_epoch)

        accelerator.save_state(os.path.join(ckpt_dir, f"checkpoint_{epoch}"), safe_serialization=False)
        if accelerator.is_main_process:
            prune_checkpoints(ckpt_dir, cfg.train.max_checkpoints)
            with open(os.path.join(ckpt_dir, "log.txt"), "a") as f:
                f.write(json.dumps({"epoch": epoch, **{f"train_{k}": v / max(it, 1) for k, v in sums.items()},
                                    **{f"val_{k}": v for k, v in val.items()}}) + "\n")
        accelerator.wait_for_everyone()

    log(f"Training time {datetime.timedelta(seconds=int(time.time() - start_time))}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
