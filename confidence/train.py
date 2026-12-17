from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from confidence.common import (
    RUN,
    BASE,
    SKY_SOURCE,
    ACCUM,
    STEPS,
    SEED,
    environment,
    load_base,
    recipe,
)
from training.io import save_json as atomic
from confidence.core import (
    ConfidenceHead,
    FrozenFeatures,
    SkyMask,
    backproject,
    confidence_target,
    confidence_loss,
)
from confidence.data import (
    cached_inventory,
    PairedDataset,
    loader,
    tensors,
    validation_keys,
)


def target_for(pred, gt, valid):
    return confidence_target(
        backproject(pred["local_points"][..., 2], pred["intrinsics"]), gt, valid
    )


def lr_at(step):
    if step < 200:
        return 5e-05 * (step + 1) / 200
    return 5e-05 * (
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - 200) / (STEPS - 200)))
    )


def validate(head, frozen, sky, data, device, rank, world):
    from datasets.real_scenes import collate_views

    head.eval()
    rows = []
    with torch.no_grad():
        for index, key in enumerate(validation_keys(data.manifest)):
            if index % world != rank:
                continue
            images, rgb, gt, valid = tensors(collate_views([data[key]]), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, feats = frozen(images)
            target, sky_mask = (target_for(pred, gt, valid), sky(rgb))
            logits = head(feats, images.shape[-2:])["depth_intrinsics"]
            _, stats = confidence_loss(logits, target, sky_mask)
            mask = target["valid"]
            scores, errors = (logits[mask].sigmoid(), target["error"][mask])
            brier = float((scores - target["target"][mask]).square().mean())
            ids = torch.linspace(
                0, len(scores) - 1, min(len(scores), 100000), device=device
            ).long()
            scores, errors = (scores[ids], errors[ids])
            order = scores.argsort(descending=True)
            coverage = {}
            for fraction in (1.0, 0.95, 0.9, 0.8, 0.5):
                err = errors[order[: max(1, round(len(order) * fraction))]]
                coverage[str(fraction)] = dict(
                    error=float(err.mean()),
                    reliable_fraction=float((err < 0.02).float().mean()),
                )
            sky_valid = sky_mask & ~mask
            rows.append(
                dict(
                    dataset=key[0],
                    frames=key[3],
                    brier=brier,
                    **stats,
                    coverage=coverage,
                    score_std=float(scores.std()),
                    sky_retained_at_half=(
                        float((logits[sky_valid].sigmoid() >= 0.5).float().mean())
                        if sky_valid.any()
                        else None
                    ),
                )
            )
    gathered = [None] * world
    dist.all_gather_object(gathered, rows)
    head.train()
    return [row for part in gathered for row in part]


def save_checkpoint(head, optimizer, step, rank, world, augmentation, validation=None):
    rng = dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        rank=rank,
        augmentation=augmentation,
    )
    states = [None] * world
    dist.all_gather_object(states, rng)
    if rank == 0:
        path = RUN / "checkpoints" / f"step_{step:05d}"
        path.mkdir(parents=True, exist_ok=False)
        state = dict(
            schema="openvgl_confidence_v1",
            step=step,
            head=head.state_dict(),
            optimizer=optimizer.state_dict(),
            rng=states,
            recipe=recipe(),
        )
        torch.save(state, path / "training.pt.tmp")
        (path / "training.pt.tmp").replace(path / "training.pt")
        torch.save(
            dict(
                state_dict=head.heads["depth_intrinsics"].state_dict(),
                base_checkpoint=str(BASE),
                step=step,
                mode="depth_intrinsics",
                activation="sigmoid",
                target_threshold=0.02,
            ),
            path / "head.pt.tmp",
        )
        (path / "head.pt.tmp").replace(path / "depth_intrinsics.pt")
        atomic(path / "complete.json", dict(complete=True, step=step))
        atomic(RUN / "latest.json", dict(step=step, checkpoint=str(path)))
        if validation is not None:
            atomic(
                RUN / "validation" / f"step_{step:05d}.json",
                dict(step=step, records=validation),
            )
            metric = float(np.mean([r["bce"] for r in validation]))
            best_path = RUN / "best.json"
            previous = json.loads(best_path.read_text()) if best_path.exists() else {}
            if metric < previous.get("validation_bce", float("inf")):
                atomic(
                    best_path,
                    dict(step=step, checkpoint=str(path), validation_bce=metric),
                )
    dist.barrier()


def train(resume=None, stop_after=None):
    last = STEPS if stop_after is None else stop_after
    if not 1 <= last <= STEPS:
        raise ValueError(f"Expected a stopping step between 1 and {STEPS}")
    environment()
    rank, world, local = (
        int(os.environ[n]) for n in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    )
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = load_base(device)
    frozen = FrozenFeatures(model)
    head = ConfidenceHead(model.geometry_head, chunk=2).to(device)
    sky = SkyMask(str(SKY_SOURCE)).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=5e-05, weight_decay=0.05, betas=(0.9, 0.95), eps=1e-08
    )
    datasets, manifest = cached_inventory()
    train_data = PairedDataset(datasets, manifest, "train")
    val_data = PairedDataset(datasets, manifest, "validation")
    start = 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        torch.set_rng_state(state["rng"][rank]["cpu"])
        torch.cuda.set_rng_state(state["rng"][rank]["cuda"])
    wrapped = DDP(head, device_ids=[local], broadcast_buffers=False)
    train_loader = loader(train_data, last, rank, start, workers=2)
    if resume:
        train_loader.load_state_dict(state["rng"][rank].get("augmentation", []))
    data_iter = iter(train_loader)
    if rank == 0:
        atomic(RUN / "config.json", recipe())
    dist.barrier()
    started = time.monotonic()
    for step in range(start, last):
        stats = []
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        for micro in range(ACCUM):
            images, rgb, gt, valid = tensors(next(data_iter), device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred, feats = frozen(images)
            target, sky_mask = (target_for(pred, gt, valid), sky(rgb))
            with wrapped.no_sync() if micro < ACCUM - 1 else nullcontext():
                logits = wrapped(feats, images.shape[-2:])["depth_intrinsics"]
                loss, detail = confidence_loss(logits, target, sky_mask)
                (loss / ACCUM).backward()
            stats.append(detail)
            del pred, feats, target, sky_mask, logits, loss, images, rgb, gt, valid
        norm = torch.nn.utils.clip_grad_norm_(
            head.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        done = step + 1
        names = ("bce", "sky_bce", "positive", "sky_fraction")
        values = torch.tensor(
            [np.mean([s[k] for s in stats]) for k in names], device=device
        )
        dist.all_reduce(values)
        values /= world
        if rank == 0:
            summary = dict(
                step=done,
                total=STEPS,
                lr=lr_at(step),
                grad_norm=float(norm),
                seconds_per_update=(time.monotonic() - started) / (done - start),
                **dict(zip(names, values.cpu().tolist())),
            )
            atomic(RUN / "progress.json", summary)
            with (RUN / "curve.jsonl").open("a") as handle:
                handle.write(json.dumps(summary) + "\n")
            print(json.dumps(summary), flush=True)
        if done % 250 == 0 or done == last:
            rows = (
                validate(head, frozen, sky, val_data, device, rank, world)
                if done % 500 == 0
                else None
            )
            save_checkpoint(
                head, optimizer, done, rank, world, train_loader.state_dict(), rows
            )
    dist.barrier()
    if rank == 0 and last == STEPS:
        atomic(RUN / "complete.json", dict(step=STEPS))
    dist.destroy_process_group()
