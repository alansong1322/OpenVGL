"""UFM's 2D flow objective (`robust_epe_covisibility`).

    L = flow_weight * mean_{covisible} rho(||flow_hat - flow||) + covisibility_weight * BCE(covis_logits, covisible)

rho is the generalized Charbonnier (Barron) loss with alpha = 0.5 and c = 0.24 px; the BCE is taken where
the covisibility label is known. UFM's own regression loss never applies its multiplier, so the weights
1.0 / 10.0 reproduce what UFM effectively trains with.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_ABS_FLOW = 2048.0          # larger ground-truth flow (px) is treated as invalid, as in UFM
OUTLIER_THRESHOLDS = (1.0, 3.0, 5.0)


def generalized_charbonnier(residual, alpha=0.5, c=0.24):
    shape = abs(alpha - 2.0)
    return (shape / alpha) * (torch.pow((residual / c) ** 2 / shape + 1.0, alpha / 2.0) - 1.0)


def flow_valid_mask(flow_gt, covisible):
    """Covisible pixels with finite, in-range ground truth."""
    return covisible & ~flow_gt.isnan().any(dim=1) & (torch.nan_to_num(flow_gt).abs().sum(dim=1) < MAX_ABS_FLOW)


class Flow2DLoss(nn.Module):
    def __init__(self, flow_weight=1.0, covisibility_weight=10.0, alpha=0.5, c=0.24):
        super().__init__()
        self.flow_weight = flow_weight
        self.covisibility_weight = covisibility_weight
        self.alpha = alpha
        self.c = c

    def forward(self, pred, gt):
        """pred: model output (flow (B, 2, H, W), covis_logits (B, 1, H, W)); gt: flow_gt.pair_targets."""
        flow_gt = gt["flow"].float()
        mask = flow_valid_mask(flow_gt, gt["non_occluded_mask"]).float()
        flow_gt = torch.nan_to_num(flow_gt, nan=0.0, posinf=0.0, neginf=0.0)
        flow_pred = torch.nan_to_num(pred["flow"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        denom = mask.sum() + 1e-4
        residual = torch.linalg.norm(flow_pred - flow_gt, dim=1)
        flow_loss = (generalized_charbonnier(residual, self.alpha, self.c) * mask).sum() / denom

        logits = pred["covis_logits"].float().squeeze(1)
        target = gt["non_occluded_mask"]
        supervised = gt["occlusion_supervision_mask"].float()
        covis_denom = supervised.sum() + 1e-6
        covis_loss = (F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
                      * supervised).sum() / covis_denom

        loss = self.flow_weight * flow_loss + self.covisibility_weight * covis_loss

        with torch.no_grad():
            predicted = logits > 0
            details = dict(flow_loss=flow_loss.detach(), covis_loss=covis_loss.detach(),
                           epe=(residual * mask).sum() / denom,
                           covis_iou=((predicted & target).float() * supervised).sum()
                           / (((predicted | target).float() * supervised).sum() + 1e-6))
            for t in OUTLIER_THRESHOLDS:
                details[f"outlier_{t:g}px"] = ((residual > t).float() * mask).sum() / denom
        return loss, details
