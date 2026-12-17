"""Flow pre-training of the OpenVGL backbone on MVImgNet: the backbone and a pairwise flow head are
trained to predict the flow between views of a sequence, supervised by a frozen UFM teacher.

    accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 8 train.py \
        data_root=/path/to/mvimgnet ckpt=weights/pretrained.safetensors

Checkpoints (accelerate state) go to <output_dir>/ckpts/checkpoint_<epoch>; a run restarts from the
latest one automatically.
"""
import datetime
import json
import math
import os
import random
import shutil
import time

import hydra
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, gather_object, set_seed
from omegaconf import OmegaConf

from dataloader import build_train_dataloader, build_val_dataloader
from openvgl.flow_utils import flow_metrics, save_flow_visualization
from openvgl.loss import FlowLoss
from openvgl.model import OpenVGL
from openvgl.teacher import UFMTeacher


def build_optimizer(cfg, model):
    """AdamW with two lr groups (backbone / head); no weight decay on biases and norm/1-d params."""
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


def build_scheduler(cfg, optimizer):
    """Linear warmup from `warmup_scale` * lr over `warmup_iters` iterations, then constant."""
    def factor(it):
        if it >= cfg.warmup_iters:
            return 1.0
        return 1.0 - (1.0 - it / cfg.warmup_iters) * (1.0 - cfg.warmup_scale)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def validate(model, teacher, loader, cfg, accelerator):
    """Flow error of the model w.r.t. the teacher on the held-out sequences."""
    model.eval()
    epe, acc = [], []
    for views in loader:
        if views is None:
            continue
        imgs = torch.stack([v["img"] for v in views], dim=1).to(accelerator.device)
        rng = random.Random(int(views[0]["idx"][0]))  # the same pairs at every validation
        gt_coords, covis, pairs = teacher(imgs, cfg.teacher.num_pairs, rng)
        with accelerator.autocast():
            pred_coords = model(imgs, pairs)
        pair_epe, pair_acc = flow_metrics(pred_coords, gt_coords, covis)
        epe += pair_epe.tolist()
        acc += pair_acc.tolist()
    epe = [x for rank_epe in gather_object([epe]) for x in rank_epe]
    acc = [x for rank_acc in gather_object([acc]) for x in rank_acc]
    model.train()
    n = max(len(epe), 1)
    return {"epe": sum(epe) / n, "acc_5px": sum(acc) / n, "num_pairs": len(epe)}


@hydra.main(version_base="1.3", config_path="configs", config_name="mvimgnet")
def main(cfg):
    ckpt_dir = os.path.join(cfg.output_dir, "ckpts")
    accelerator = Accelerator(
        mixed_precision=cfg.train.mixed_precision,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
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

    # model, teacher, loss, optimizer
    model = OpenVGL(**cfg.model, ckpt=cfg.ckpt, backbone_ckpt=cfg.backbone_ckpt, dinov2_ckpt=cfg.dinov2_ckpt)
    teacher = UFMTeacher(accelerator.device, cfg.teacher.name, cfg.teacher.min_covis_ratio)
    loss_fn = FlowLoss()
    optimizer = build_optimizer(cfg.train.optimizer, model)
    scheduler = build_scheduler(cfg.train.lr_scheduler, optimizer)

    # data (the loaders shard samples over ranks themselves, so they are not passed to accelerate)
    train_loader = build_train_dataloader(cfg, accelerator.process_index, accelerator.num_processes)
    val_loader = build_val_dataloader(cfg, accelerator.process_index, accelerator.num_processes)

    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    # resume from the latest checkpoint
    start_epoch = 0
    ckpts = sorted((d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint_")) if os.path.isdir(ckpt_dir) else [],
                   key=lambda d: int(d.split("_")[1]))
    if ckpts:
        log(f"Resuming from {ckpts[-1]}")
        accelerator.load_state(os.path.join(ckpt_dir, ckpts[-1]))
        start_epoch = int(ckpts[-1].split("_")[1]) + 1

    model.train()
    start_time = time.time()
    for epoch in range(start_epoch, cfg.train.num_epoch):
        train_loader.dataset.set_epoch(epoch, base_seed=cfg.train.base_seed)
        train_loader.batch_sampler.set_epoch(epoch, base_seed=cfg.train.base_seed)

        loss_sum, num_iters, grad_norm, t0 = 0.0, 0, 0.0, time.time()
        for it, views in enumerate(train_loader):
            if it >= cfg.train.iters_per_epoch:
                break
            step = epoch * cfg.train.iters_per_epoch + it
            imgs = torch.stack([v["img"] for v in views], dim=1).to(accelerator.device, non_blocking=True)
            gt_coords, covis, pairs = teacher(imgs, cfg.teacher.num_pairs)

            with accelerator.accumulate(model):
                with accelerator.autocast():
                    pred_coords = model(imgs, pairs)
                loss = loss_fn(pred_coords, gt_coords, covis)
                if loss > cfg.train.clip_loss:
                    loss = loss * 0.0
                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"loss is {loss.item()} at iteration {step}")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            loss_value = accelerator.gather(loss.detach().reshape(1)).mean().item()
            loss_sum, num_iters = loss_sum + loss_value, num_iters + 1
            if (it + 1) % cfg.train.print_freq == 0:
                lrs = [g["lr"] for g in optimizer.param_groups]
                log(f"epoch {epoch} [{it + 1}/{cfg.train.iters_per_epoch}] loss {loss_value:.4f} "
                    f"({loss_sum / num_iters:.4f}) grad_norm {float(grad_norm):.3f} "
                    f"lr {max(lrs):.2e}/{min(lrs):.2e} {(time.time() - t0) / (it + 1):.2f}s/it", flush=True)
                accelerator.log({"train/loss": loss_value, "train/grad_norm": float(grad_norm), "lr": max(lrs)},
                                step=step)
            if cfg.train.vis_freq > 0 and step % cfg.train.vis_freq == 0 and accelerator.is_main_process:
                save_flow_visualization(os.path.join(cfg.output_dir, "flow_vis", f"iter_{step:08d}.jpg"),
                                        imgs, pairs, pred_coords.detach(), gt_coords, covis)

        val = validate(model, teacher, val_loader, cfg, accelerator)
        log(f"epoch {epoch} validation ({val['num_pairs']} pairs): epe {val['epe']:.3f} px, "
            f"acc_5px {val['acc_5px']:.2f} %", flush=True)
        accelerator.log({f"val/{k}": v for k, v in val.items()}, step=(epoch + 1) * cfg.train.iters_per_epoch)

        accelerator.save_state(os.path.join(ckpt_dir, f"checkpoint_{epoch}"), safe_serialization=False)
        if accelerator.is_main_process:
            ckpts = sorted((d for d in os.listdir(ckpt_dir) if d.startswith("checkpoint_")),
                           key=lambda d: int(d.split("_")[1]))
            for old in ckpts[:-cfg.train.max_checkpoints]:
                shutil.rmtree(os.path.join(ckpt_dir, old), ignore_errors=True)
            with open(os.path.join(ckpt_dir, "log.txt"), "a") as f:
                f.write(json.dumps({"epoch": epoch, "train_loss": loss_sum / max(num_iters, 1),
                                    **{f"val_{k}": v for k, v in val.items()}}) + "\n")
        accelerator.wait_for_everyone()

    log(f"Training time {datetime.timedelta(seconds=int(time.time() - start_time))}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
