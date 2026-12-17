"""Train the camera & geometry heads on top of the OpenVGL backbone (backbone fine-tuned with a
smaller learning rate) on Matterport3D.

    accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 2 -m tasks.camera_geometry.train \
        data_root=/path/to/matterport3d/v1/scans backbone_ckpt=weights/pretrained.safetensors

Checkpoints (accelerate state) go to <output_dir>/ckpts/checkpoint_<epoch>; a run restarts from the
latest one automatically.
"""
import datetime
import json
import math
import os
import time

import hydra
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, gather_object, set_seed
from hydra.utils import instantiate
from omegaconf import OmegaConf

from dataloader import build_eval_dataloader, build_train_dataloader
from tasks.common import build_optimizer, latest_checkpoint, prune_checkpoints, to_device

from .loss import CamPointLoss
from .metrics import sequence_metrics
from .model import OpenVGL


@torch.no_grad()
def validate(model, loader, accelerator):
    model.eval()
    sums, cnt = {}, 0
    for views in loader:
        if views is None:
            continue
        views = to_device(views, accelerator.device)
        imgs = torch.stack([v["img"] for v in views], dim=1)
        with accelerator.autocast():
            pred = model(imgs)
        for k, v in sequence_metrics(pred, views, chamfer=False).items():
            sums[k] = sums.get(k, 0.0) + v
        cnt += 1
    total, n = {}, 0
    for rank_sums, rank_cnt in gather_object([(sums, cnt)]):
        n += rank_cnt
        for k, v in rank_sums.items():
            total[k] = total.get(k, 0.0) + v
    model.train()
    return {k: v / max(n, 1) for k, v in total.items()} | {"num_sequences": n}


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

    # model, loss, optimizer
    model = OpenVGL(**cfg.model, backbone_ckpt=cfg.backbone_ckpt)
    loss_fn = CamPointLoss()
    optimizer = build_optimizer(cfg.train.optimizer, model)
    total_steps = cfg.train.num_epoch * cfg.train.iters_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[min(cfg.train.optimizer.lr, g["lr"]) for g in optimizer.param_groups],
        total_steps=total_steps,
        pct_start=cfg.train.lr_scheduler.pct_start,
        anneal_strategy=cfg.train.lr_scheduler.anneal_strategy,
        div_factor=cfg.train.lr_scheduler.div_factor,
        final_div_factor=cfg.train.lr_scheduler.final_div_factor,
    )

    # data (the train loader shards samples over ranks itself, so it is not passed to accelerate)
    train_loader = build_train_dataloader(cfg, accelerator.process_index, accelerator.num_processes)
    val_dataset = instantiate(cfg.val_dataset)
    val_indices = list(range(len(val_dataset)))[accelerator.process_index::accelerator.num_processes]
    val_loader = build_eval_dataloader(val_dataset, val_indices, num_workers=4)

    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    # resume from the latest checkpoint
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
            views = to_device(views, accelerator.device)
            imgs = torch.stack([v["img"] for v in views], dim=1)
            with accelerator.autocast():
                pred = model(imgs)
            loss, details = loss_fn(pred, views)
            if loss > cfg.train.clip_loss:
                loss = loss * 0.0
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            stats = {"loss": loss.detach(), **details}
            stats = {k: accelerator.gather(v.reshape(1)).mean().item() for k, v in stats.items()}
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v
            if (it + 1) % cfg.train.print_freq == 0:
                lrs = [g["lr"] for g in optimizer.param_groups]
                avg = " ".join(f"{k} {v:.4f} ({sums[k] / (it + 1):.4f})" for k, v in stats.items())
                log(f"epoch {epoch} [{it + 1}/{cfg.train.iters_per_epoch}] {avg} grad_norm {float(grad_norm):.3f} "
                    f"lr {max(lrs):.2e}/{min(lrs):.2e} {(time.time() - t0) / (it + 1):.2f}s/it", flush=True)
                accelerator.log({f"train/{k}": v for k, v in stats.items()} | {"lr": max(lrs)}, step=step)

        val = validate(model, val_loader, accelerator)
        log(f"epoch {epoch} validation ({val['num_sequences']} regions): "
            + " ".join(f"{k} {v:.4f}" for k, v in val.items() if k != "num_sequences"), flush=True)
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
