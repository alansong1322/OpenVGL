"""Evaluate a trained 3D scene flow model on dense clips of the PointOdyssey test split.

    python -m tasks.scene_flow.evaluate data_root=/path/to/PointOdyssey \
        ckpt=outputs/scene_flow_pointodyssey/ckpts/checkpoint_54

Protocol (`eval` in config.yaml): `num_clips` clips of `num_frames` consecutive frames at 518x336,
query frame 0. Candidate clips are drawn with a fixed seed (`clip_seed`); a candidate is kept if it has
more than 100 ground-truth pixels and at least one point moving more than 1 cm, so the clip set is
the same for every model. Predictions are converted to metres with the ground-truth scene scale (no
further alignment) and scored on the ground-truth pixels of the central 512 columns. Prints and saves
(<output_dir>/eval_pointodyssey_test_<frames>f.json) APD / EPE over all points and over dynamic points.
"""
import json
import os
import time

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset

from dataloader import collate_views
from tasks.common import to_device

from .metrics import MotionMetrics
from .model import SceneFlowModel
from .train import motion_targets


class CandidateClips(Dataset):
    """Candidate clip k is drawn from an rng seeded by the k-th integer of a seeded stream, so candidates
    can be loaded in parallel and still come out in a fixed order."""

    def __init__(self, dataset, seed, num_candidates=100000):
        self.dataset = dataset
        self.seeds = np.random.default_rng(seed).integers(1 << 31, size=num_candidates)

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, k):
        self.dataset._rng = np.random.default_rng(int(self.seeds[k]))
        try:
            return self.dataset[int(self.dataset._rng.integers(len(self.dataset)))]
        except Exception:
            return None


def keep_clip(views):
    """More than 100 ground-truth pixels and at least one point moving more than 1 cm."""
    valid = torch.from_numpy(views[0]["dp_valid"])
    dp = torch.from_numpy(np.stack([v["dp_gt"] for v in views]))
    return valid.sum() > 100 and bool((dp[:, valid].norm(dim=-1) > 0.01).any())


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def main(cfg):
    assert cfg.ckpt is not None, "set ckpt=<checkpoint dir or weights file>"
    ckpt = os.path.join(cfg.ckpt, "pytorch_model.bin") if os.path.isdir(cfg.ckpt) else cfg.ckpt
    model = SceneFlowModel(**{**cfg.model, "use_checkpoint": False}, ckpt=ckpt).cuda().eval()

    ev = cfg.eval
    dataset = instantiate(cfg.val_dataset, frame_num=ev.num_frames, strides=list(ev.strides),
                          resolution=[list(ev.resolution)], query_idx=ev.query_idx)
    loader = DataLoader(CandidateClips(dataset, ev.clip_seed), batch_size=None, num_workers=4,
                        collate_fn=lambda x: x)
    x0, x1 = ev.columns

    metrics, n, t0 = MotionMetrics(), 0, time.time()
    for views in loader:
        if views is None or not keep_clip(views):
            continue
        views = to_device(collate_views([views]), "cuda")
        imgs, dp, valid, q, scale = motion_targets(views)
        valid[..., :x0] = False
        valid[..., x1:] = False
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(imgs, query_idx=q)["motion"].float()
        metrics.update(pred, dp, valid, scale)
        n += 1
        if n % 10 == 0:
            r = metrics.compute()
            print(f"[{n}/{ev.num_clips}] apd_dyn {r.get('apd_dyn', float('nan')):.4f} "
                  f"epe_dyn {r.get('epe_dyn', float('nan')):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if n == ev.num_clips:
            break

    result = metrics.compute() | dict(ckpt=cfg.ckpt, num_frames=ev.num_frames, query_idx=ev.query_idx)
    print(json.dumps(result, indent=1))
    os.makedirs(cfg.output_dir, exist_ok=True)
    out = os.path.join(cfg.output_dir, f"eval_pointodyssey_test_{ev.num_frames}f.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
