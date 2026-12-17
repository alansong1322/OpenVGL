"""3D motion metrics, following the track metrics of 4RC (eval/track/track_eval_util.py).

Per clip, with d = ||dP_hat - dP|| (metres) over all valid query pixels and all target frames:
  * apd: fraction of d <= {0.1, 0.3, 0.5, 1.0} m, averaged over the 4 thresholds;
  * epe: mean d;
  * apd_dyn / epe_dyn: the same over dynamic points, i.e. points whose accumulated ground-truth motion
    sum_t ||P_t - P_{t-1}|| exceeds 1 cm.
Metrics are averaged over clips (the dynamic ones over clips that contain dynamic points).

The models predict displacements only (no geometry head). With the ground-truth query point as
anchor, the error of the absolute track X_q + dP equals the displacement error, so the metrics
compare displacements directly.
"""
from collections import defaultdict

import torch

THRESHOLDS = (0.1, 0.3, 0.5, 1.0)
DYNAMIC_THRESHOLD = 0.01


def apd_epe(d):
    """d: tensor of distances (metres) -> (apd, epe)."""
    return sum((d <= t).float().mean().item() for t in THRESHOLDS) / len(THRESHOLDS), d.mean().item()


def clip_metrics(pred, gt):
    """pred / gt: (S, N, 3) displacements in metres (N tracked points) -> dict."""
    d = (pred - gt).norm(dim=-1)
    out = {}
    out["apd"], out["epe"] = apd_epe(d)
    dyn = (gt[1:] - gt[:-1]).norm(dim=-1).sum(dim=0) > DYNAMIC_THRESHOLD
    out["dyn_frac"] = dyn.float().mean().item()
    if dyn.any():
        out["apd_dyn"], out["epe_dyn"] = apd_epe(d[:, dyn])
    return out


class MotionMetrics:
    """Accumulates clip_metrics over clips."""

    def __init__(self):
        self.sums = defaultdict(float)
        self.n = 0
        self.n_dyn = 0

    def update(self, pred, gt, valid, scale):
        """pred / gt: (B, S, H, W, 3) in units of the scene scale; valid: (B, H, W); scale: (B,) metres per unit."""
        for b in range(pred.shape[0]):
            m = valid[b]
            if m.sum() == 0:
                continue
            res = clip_metrics(pred[b].float()[:, m] * scale[b], gt[b].float()[:, m] * scale[b])
            for k, v in res.items():
                self.sums[k] += v
            self.n += 1
            self.n_dyn += "apd_dyn" in res

    def compute(self):
        out = {"num_clips": self.n}
        for k, v in self.sums.items():
            n = self.n_dyn if k.endswith("_dyn") else self.n
            if n:
                out[k] = v / n
        return out

    def state(self):
        return dict(self.sums), self.n, self.n_dyn

    @classmethod
    def merge(cls, states):
        """Combine `state()`s gathered from several ranks."""
        m = cls()
        for sums, n, n_dyn in states:
            for k, v in sums.items():
                m.sums[k] += v
            m.n += n
            m.n_dyn += n_dyn
        return m
