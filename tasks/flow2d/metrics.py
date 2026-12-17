"""2D flow and covisibility metrics, pixel-weighted over the whole evaluation set.

On covisible pixels with valid ground truth (the pixels the loss supervises):
    epe                 mean end-point error (px)
    apd                 mean over thresholds {1, 2, 4, 8, 16} px of the fraction of pixels with error below
                        the threshold (the delta-average accuracy of point-tracking benchmarks; higher is better)
    outlier_{1,3,5}px   fraction of pixels with error above the threshold
Elsewhere:
    epe_occluded        end-point error on pixels that project into the target but are occluded there
                        (never supervised)
    covis_iou / covis_accuracy   covisibility prediction (logit > 0), where the label is known
"""
import torch

from .loss import OUTLIER_THRESHOLDS, flow_valid_mask

APD_THRESHOLDS = (1.0, 2.0, 4.0, 8.0, 16.0)


class Flow2DMetrics:
    def __init__(self, device="cpu"):
        self.keys = (["epe", "pixels", "epe_occluded", "occluded_pixels", "covis_correct", "covis_inter",
                      "covis_union", "covis_pixels", "pairs", "gt_checksum"]
                     + [f"within_{t:g}px" for t in APD_THRESHOLDS] + [f"outlier_{t:g}px" for t in OUTLIER_THRESHOLDS])
        self.sums = torch.zeros(len(self.keys), dtype=torch.float64, device=device)

    def _add(self, key, value):
        self.sums[self.keys.index(key)] += value.double() if torch.is_tensor(value) else value

    @torch.no_grad()
    def update(self, pred, gt):
        flow_gt = gt["flow"].float()
        covisible = gt["non_occluded_mask"]
        mask = flow_valid_mask(flow_gt, covisible)
        occluded = gt["fov_mask"] & flow_valid_mask(flow_gt, torch.ones_like(covisible)) & ~covisible
        flow_gt = torch.nan_to_num(flow_gt, nan=0.0, posinf=0.0, neginf=0.0)
        residual = torch.linalg.norm(torch.nan_to_num(pred["flow"].float()) - flow_gt, dim=1).double()

        self._add("epe", residual[mask].sum())
        self._add("pixels", mask.sum())
        self._add("epe_occluded", residual[occluded].sum())
        self._add("occluded_pixels", occluded.sum())
        for t in APD_THRESHOLDS:
            self._add(f"within_{t:g}px", (residual[mask] < t).sum())
        for t in OUTLIER_THRESHOLDS:
            self._add(f"outlier_{t:g}px", (residual[mask] > t).sum())

        predicted = pred["covis_logits"].float().squeeze(1) > 0
        known = gt["occlusion_supervision_mask"]
        self._add("covis_correct", ((predicted == covisible) & known).sum())
        self._add("covis_inter", (predicted & covisible & known).sum())
        self._add("covis_union", ((predicted | covisible) & known).sum())
        self._add("covis_pixels", known.sum())
        self._add("pairs", flow_gt.shape[0])
        # checksum of the ground truth: equal across models iff they were evaluated on the same data
        self._add("gt_checksum", (flow_gt.double() * mask.unsqueeze(1)).sum())

    def compute(self, sums=None):
        s = dict(zip(self.keys, (self.sums if sums is None else sums).tolist()))
        px = max(s["pixels"], 1.0)
        out = dict(epe=s["epe"] / px,
                   apd=sum(s[f"within_{t:g}px"] for t in APD_THRESHOLDS) / len(APD_THRESHOLDS) / px)
        out.update({f"outlier_{t:g}px": s[f"outlier_{t:g}px"] / px for t in OUTLIER_THRESHOLDS})
        out.update({f"apd_within_{t:g}px": s[f"within_{t:g}px"] / px for t in APD_THRESHOLDS})
        out.update(epe_occluded=s["epe_occluded"] / max(s["occluded_pixels"], 1.0),
                   covis_iou=s["covis_inter"] / max(s["covis_union"], 1.0),
                   covis_accuracy=s["covis_correct"] / max(s["covis_pixels"], 1.0),
                   directed_pairs=int(s["pairs"]), data_fingerprint=round(s["gt_checksum"], 3))
        return out
