"""Evaluate a trained camera & geometry model on the Matterport3D test scenes.

    python -m tasks.camera_geometry.evaluate data_root=/path/to/matterport3d/v1/scans ckpt=outputs/camera_geometry_mp3d/ckpts/checkpoint_19

Every test region is evaluated once with `eval.num_views` views (frames depend only on the region,
so results are reproducible). Prints and saves (<output_dir>/eval_<split>_n<views>.json) the mean
over regions of pose AUC@15/30, RRA/RTA@5/15/30, point-map MSE and Chamfer distance.
"""
import json
import os
import time

import hydra
import torch
from hydra.utils import instantiate

from dataloader import build_eval_dataloader
from tasks.common import to_device

from .metrics import sequence_metrics
from .model import OpenVGL


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def main(cfg):
    assert cfg.ckpt is not None, "set ckpt=<checkpoint dir or weights file>"
    ckpt = cfg.ckpt
    if os.path.isdir(ckpt):
        ckpt = os.path.join(ckpt, "pytorch_model.bin")
    model = OpenVGL(**{**cfg.model, "use_checkpoint": False}, ckpt=ckpt).cuda().eval()

    dataset = instantiate(cfg.val_dataset, eval_split=cfg.eval.split, frame_num=cfg.eval.num_views)
    loader = build_eval_dataloader(dataset, num_workers=cfg.eval.num_workers, seed=cfg.eval.seed)

    sums, n, failed, t0 = {}, 0, 0, time.time()
    for i, views in enumerate(loader):
        if views is None:
            failed += 1
            continue
        views = to_device(views, "cuda")
        imgs = torch.stack([v["img"] for v in views], dim=1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(imgs)
        for k, v in sequence_metrics(pred, views, seed=cfg.eval.seed + i, chamfer=cfg.eval.chamfer).items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
        if n % 50 == 0:
            print(f"[{n}/{len(loader)}] auc_15 {sums['auc_15'] / n:.3f} rta_15 {sums['rta_15'] / n:.3f} "
                  f"mse {sums['mse'] / n:.3f} ({time.time() - t0:.0f}s)", flush=True)

    result = {k: v / n for k, v in sums.items()} | dict(num_sequences=n, num_failed=failed, ckpt=cfg.ckpt,
                                                         split=cfg.eval.split, num_views=cfg.eval.num_views)
    print(json.dumps(result, indent=1))
    os.makedirs(cfg.output_dir, exist_ok=True)
    out = os.path.join(cfg.output_dir, f"eval_{cfg.eval.split}_n{cfg.eval.num_views}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
