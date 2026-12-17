"""3D motion loss of 4RC (aleatoric loss on displacements and on their temporal differences).

    L = l(dP_hat, dP, S) + l(dP_hat[t+1] - dP_hat[t], dP[t+1] - dP[t], S_t,t+1),
    l(y_hat, y, S) = S * ||y_hat - y|| - alpha * log(S)

S >= 1 is the predicted confidence (S of a transition = mean of its two endpoints). As in 4RC, in a
fraction `topk_prob` of the iterations only the top 20-30% of pixels by displacement magnitude are
supervised, so that static pixels do not dominate.
"""
import numpy as np
import torch
import torch.nn as nn


def _aleatoric(pred, gt, conf, mask, alpha):
    """pred / gt (B, S, H, W, 3), conf / mask (B, S, H, W) -> scalar."""
    if mask.sum() == 0:
        return pred.sum() * 0.0
    err = (pred - gt).norm(dim=-1)
    return (conf * err - alpha * torch.log(conf))[mask].mean()


class MotionLoss(nn.Module):
    def __init__(self, alpha=0.2, grad_weight=1.0, topk_prob=0.8, topk_range=(0.2, 0.3)):
        super().__init__()
        self.alpha = alpha
        self.grad_weight = grad_weight
        self.topk_prob = topk_prob
        self.topk_range = tuple(topk_range)

    def _topk_mask(self, gt, valid, sparse):
        """Keep the pixels with the largest displacement (over time) in a fraction of iterations."""
        if not sparse or self.topk_prob <= 0 or np.random.rand() >= self.topk_prob:
            return valid
        frac = float(np.random.uniform(*self.topk_range))
        score = gt.norm(dim=-1).amax(dim=1)                                    # (B, H, W)
        score = torch.where(valid, score, torch.full_like(score, -1.0)).flatten(1)
        out = torch.zeros_like(score, dtype=torch.bool)
        for b, n_valid in enumerate(valid.flatten(1).sum(dim=1).tolist()):
            k = int(n_valid * frac)
            if k < 1:
                out[b] = valid[b].flatten()
            else:
                out[b, torch.topk(score[b], k).indices] = True
        return out.view_as(valid)

    def forward(self, pred, gt, valid, sparse=True):
        """
        pred: model output dict with motion (B, S, H, W, 3) and motion_conf (B, S, H, W);
        gt: (B, S, H, W, 3) ground-truth displacement (same units); valid: (B, H, W) query-frame pixels with GT;
        sparse: allow the top-k supervision (training); False supervises every valid pixel (validation).
        """
        motion, conf = pred["motion"], pred["motion_conf"]
        mask = self._topk_mask(gt, valid, sparse).unsqueeze(1).expand_as(conf)
        point_loss = _aleatoric(motion, gt, conf, mask, self.alpha)
        loss, details = point_loss, {"point_loss": point_loss.detach()}

        if motion.shape[1] > 1 and self.grad_weight > 0:
            grad_loss = _aleatoric(motion[:, 1:] - motion[:, :-1], gt[:, 1:] - gt[:, :-1],
                                   0.5 * (conf[:, 1:] + conf[:, :-1]), mask[:, 1:], self.alpha)
            loss = loss + self.grad_weight * grad_loss
            details["grad_loss"] = grad_loss.detach()

        with torch.no_grad():
            if mask.sum() > 0:
                details["epe"] = (motion - gt).norm(dim=-1)[mask].mean()
        return loss, details
