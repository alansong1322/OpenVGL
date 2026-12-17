"""Flow pre-training objective: a robust loss between the predicted and the pseudo ground-truth
correspondence of every covisible pixel."""
import torch
import torch.nn as nn


def generalized_charbonnier(x, alpha=0.5, c=0.24):
    """Generalized Charbonnier (Barron) loss used by UFM, for residuals x >= 0."""
    return (abs(alpha - 2.0) / alpha) * (((x / c) ** 2 / abs(alpha - 2.0) + 1.0) ** (alpha / 2.0) - 1.0)


class FlowLoss(nn.Module):
    def forward(self, pred_coords, gt_coords, covis_masks):
        """pred_coords, gt_coords: (B, S, H, W, 2) in NDC; covis_masks: (B, S, H, W) bool."""
        dist = torch.norm(pred_coords[covis_masks] - gt_coords[covis_masks], dim=-1)
        loss = generalized_charbonnier(dist).mean()
        if not torch.isfinite(loss):
            # no covisible pixel in the whole batch (or a non-finite prediction): skip this step
            print(f"[FlowLoss] loss is {loss.item()}, zeroing it", flush=True)
            loss = torch.nan_to_num(pred_coords).sum() * 0.0
        return loss
