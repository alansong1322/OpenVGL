"""Shared scale for a sequence of predicted local point maps."""

import torch


def align_points_scale(points_src, points_tgt, weight, eps=1e-7):
    """Minimize the weighted L1 residual using a weighted median of coordinate ratios."""
    x = points_src.flatten(-2)
    y = points_tgt.flatten(-2)
    w = weight[..., None].expand_as(points_src).flatten(-2)
    sign = torch.sign(x)
    x, y = x * sign, y * sign
    ratios, order = (y / x.clamp_min(eps)).sort(dim=-1)
    mass = torch.gather(x * w, dim=-1, index=order)
    derivative = 2 * mass.cumsum(dim=-1) - mass.sum(dim=-1, keepdim=True)
    index = torch.searchsorted(
        derivative, torch.zeros_like(derivative[..., :1]), side="left"
    )
    return ratios.gather(-1, index.clamp_max(ratios.shape[-1] - 1)).squeeze(-1)
