"""Train the 2D flow / covisibility head on top of the OpenVGL backbone (backbone fine-tuned with a
smaller learning rate) on StaticThings3D image pairs.

    accelerate launch --config_file configs/accelerate/ddp.yaml --num_processes 2 -m tasks.flow2d.train \
        data_root=/path/to/StaticThings3D_processed backbone_ckpt=weights/pretrained.safetensors

Ground truth is computed on the GPU from depth and poses (flow_gt.py). One pass over the training
sequences is short (~2.2K sequences, one random curated pair each), so the loader is cycled within an
epoch; every visit to a sequence draws a different pair. Checkpoints (accelerate state) go to
<output_dir>/ckpts/checkpoint_<epoch>; a run restarts from the latest one automatically.
"""
import datetime
import json
import math
import os
import time

import hydra
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, set_seed
from omegaconf import OmegaConf

from dataloader import build_pair_dataloader, seed_worker_globals
from dataloader.staticthings3d import StaticThings3DDataset
from tasks.common import build_optimizer, latest_checkpoint, prune_checkpoints, to_device

from .flow_gt import pair_targets
from .loss import Flow2DLoss
from .metrics import Flow2DMetrics
from .model import Flow2DModel


def build_dataset(cfg, split, resolution, **kwargs):
    return StaticThings3DDataset(data_root=cfg.data_root, pairs_path=cfg.pairs_path, split=split,
                                 val_fraction=cfg.data.val_fraction, split_seed=cfg.data.split_seed,
                                 max_depth=cfg.data.max_depth, resolution=resolution, seed=cfg.seed, **kwargs)


def targets(cfg, views, symmetrize):
    return pair_targets(views, cfg.data.reproj_thresh, cfg.data.min_covisible_ratio, symmetrize)


def cosine_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio):
    """Linear warmup, then cosine decay to min_lr_ratio x the base learning rate (per optimizer step)."""
    def factor(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def cycle(loader, epoch):
    """Endless iterator over the loader; every pass reshuffles the sequences."""
    p = 0
    while True:
        loader.batch_sampler.set_epoch(epoch * 1000 + p)
        yield from loader
        p += 1


@torch.no_grad()
def validate(cfg, model, loader, accelerator):
    model.eval()
    metrics = Flow2DMetrics(accelerator.device)
    loader.batch_sampler.set_epoch(0)          # same pairs after every epoch
    loader.generator.manual_seed(cfg.seed)
    for it, views in enumerate(loader):
        if it >= cfg.train.val_iters:
            break
        imgs, gt = targets(cfg, to_device(views, accelerator.device), cfg.model.symmetrize)
        with accelerator.autocast():
            pred = model(imgs)
        metrics.update(pred, gt)
    model.train()
    return metrics.compute(accelerator.reduce(metrics.sums, reduction="sum"))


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
    set_seed(cfg.seed + accelerator.process_index)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    log = accelerator.print
    if accelerator.is_main_process:
        os.makedirs(ckpt_dir, exist_ok=True)
        log(OmegaConf.to_yaml(cfg))
    if cfg.train.use_wandb:
        accelerator.init_trackers(cfg.name, config=OmegaConf.to_container(cfg, resolve=True))

    # model, loss, optimizer, schedule
    model = Flow2DModel(**cfg.model, backbone_ckpt=cfg.backbone_ckpt)
    loss_fn = Flow2DLoss(**cfg.loss)
    optimizer = build_optimizer(cfg.train.optimizer, model)
    iters = cfg.train.iters_per_epoch
    scheduler = cosine_with_warmup(optimizer, cfg.train.warmup_epochs * iters, cfg.train.num_epoch * iters,
                                   cfg.train.min_lr_ratio)

    # data: fixed-size batches of pairs, sharded over ranks by the sampler (not passed to accelerate)
    rank, world = accelerator.process_index, accelerator.num_processes
    d = cfg.data
    train_set = build_dataset(cfg, "train", d.train.resolution, augment=d.train.augment, aug_crop=d.train.aug_crop,
                              aug_focal=d.train.aug_focal, shuffle=True)
    val_set = build_dataset(cfg, "val", d.val.resolution, shuffle=False)
    train_loader = build_pair_dataloader(train_set, d.train.batch_size_per_gpu, d.num_workers, world, rank,
                                         seed=cfg.seed, persistent_workers=True)
    val_loader = build_pair_dataloader(val_set, d.val.batch_size_per_gpu, d.num_workers, world, rank,
                                       seed=cfg.seed, generator=torch.Generator().manual_seed(cfg.seed),
                                       worker_init_fn=seed_worker_globals)

    # the scheduler is stepped by hand once per optimizer step (a prepared scheduler would step
    # num_processes times) and registered so that it is saved with the checkpoints
    model, optimizer = accelerator.prepare(model, optimizer)
    accelerator.register_for_checkpointing(scheduler)

    start_epoch = 0
    last = latest_checkpoint(ckpt_dir)
    if last:
        log(f"Resuming from {last}")
        accelerator.load_state(os.path.join(ckpt_dir, last))
        start_epoch = int(last.split("_")[1]) + 1

    model.train()
    start_time = time.time()
    for epoch in range(start_epoch, cfg.train.num_epoch):
        sums, t0 = {}, time.time()
        for it, views in enumerate(cycle(train_loader, epoch)):
            if it >= iters:
                break
            step = epoch * iters + it
            imgs, gt = targets(cfg, to_device(views, accelerator.device), cfg.model.symmetrize)
            with accelerator.autocast():
                pred = model(imgs)
            loss, details = loss_fn(pred, gt)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if (it + 1) % cfg.train.print_freq == 0:
                stats = {"loss": loss.detach(), **details}
                stats = {k: accelerator.gather(v.reshape(1)).mean().item() for k, v in stats.items()}
                for k, v in stats.items():
                    sums[k] = sums.get(k, 0.0) + v
                avg = " ".join(f"{k} {v:.4f}" for k, v in stats.items())
                log(f"epoch {epoch} [{it + 1}/{iters}] {avg} grad_norm {float(grad_norm):.3f} "
                    f"lr {scheduler.get_last_lr()[0]:.2e} {(time.time() - t0) / (it + 1):.2f}s/it", flush=True)
                accelerator.log({f"train/{k}": v for k, v in stats.items()}, step=step)

        val = validate(cfg, model, val_loader, accelerator)
        log(f"epoch {epoch} validation: " + " ".join(f"{k} {v:.4f}" for k, v in val.items()), flush=True)
        accelerator.log({f"val/{k}": v for k, v in val.items()}, step=(epoch + 1) * iters)

        accelerator.save_state(os.path.join(ckpt_dir, f"checkpoint_{epoch}"), safe_serialization=False)
        if accelerator.is_main_process:
            prune_checkpoints(ckpt_dir, cfg.train.max_checkpoints)
            n = max(1, iters // cfg.train.print_freq)
            with open(os.path.join(ckpt_dir, "log.txt"), "a") as f:
                f.write(json.dumps({"epoch": epoch, **{f"train_{k}": v / n for k, v in sums.items()},
                                    **{f"val_{k}": v for k, v in val.items()}}) + "\n")
        accelerator.wait_for_everyone()

    log(f"Training time {datetime.timedelta(seconds=int(time.time() - start_time))}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
