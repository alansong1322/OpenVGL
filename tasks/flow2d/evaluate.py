"""Evaluate a trained 2D flow model on the held-out StaticThings3D sequences.

    python -m tasks.flow2d.evaluate data_root=/path/to/StaticThings3D_processed \
        ckpt=outputs/flow2d_staticthings3d/ckpts/checkpoint_47

Protocol (`eval` in config.yaml): the 45 held-out sequences at 518x392, batches of 6 pairs, symmetrized
(both directions scored). The sequence list is walked `passes` (20) times and every visit draws another
curated pair, so 1680 directed pairs are scored. All sampling is seeded, so every model sees the same
pairs; `data_fingerprint` in the output is a checksum of the ground truth and must match across models.
Metrics are pixel-weighted (metrics.py). Prints and saves <output_dir>/eval_staticthings3d_<split>.json.
"""
import json
import os
import time

import hydra
import torch

from dataloader import build_pair_dataloader, seed_worker_globals
from tasks.common import to_device

from .metrics import Flow2DMetrics
from .model import Flow2DModel
from .train import build_dataset, targets


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def main(cfg):
    assert cfg.ckpt is not None, "set ckpt=<checkpoint dir or weights file>"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = Flow2DModel(**{**cfg.model, "use_checkpoint": False}, ckpt=cfg.ckpt).cuda().eval()

    ev = cfg.eval
    dataset = build_dataset(cfg, ev.split, [list(ev.resolution)], shuffle=False)
    generator = torch.Generator().manual_seed(ev.seed)
    loader = build_pair_dataloader(dataset, ev.batch_size, ev.num_workers, seed=ev.seed, generator=generator,
                                   worker_init_fn=seed_worker_globals)

    metrics, n, t0 = Flow2DMetrics("cuda"), 0, time.time()
    total = ev.passes * len(loader)
    for p in range(ev.passes):
        loader.batch_sampler.set_epoch(p)
        for views in loader:
            imgs, gt = targets(cfg, to_device(views, "cuda"), cfg.model.symmetrize)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(imgs)
            metrics.update(pred, gt)
            n += 1
            if n % 20 == 0 or n == total:
                r = metrics.compute()
                print(f"[{n}/{total}] epe {r['epe']:.4f} apd {r['apd']:.4f} outlier_3px {r['outlier_3px']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    result = metrics.compute() | dict(ckpt=cfg.ckpt, split=ev.split, passes=ev.passes,
                                      resolution=list(ev.resolution), seed=ev.seed)
    print(json.dumps(result, indent=1))
    os.makedirs(cfg.output_dir, exist_ok=True)
    out = os.path.join(cfg.output_dir, f"eval_staticthings3d_{ev.split}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
