"""Flow representation, metrics and visualization.

The model predicts, for every pixel of the source view, the location of its correspondence in the
target view in normalized device coordinates (PyTorch3D convention): the top-left pixel center is
(1, 1), the bottom-right one (-1, -1), i.e. +x points left and +y up.
"""
import os

import torch
from torchvision.utils import flow_to_image, save_image


def pixel_grid(H, W, device=None):
    """(H, W, 2) pixel coordinates (x, y)."""
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    return torch.stack([xs, ys], dim=-1).float()


def pixels_to_ndc(coords_px, H, W):
    """(..., 2) pixel coordinates (x in [0, W-1], y in [0, H-1]) -> NDC."""
    scale = coords_px.new_tensor([max(W - 1, 1), max(H - 1, 1)])
    return 1.0 - coords_px / scale * 2.0


def ndc_to_pixels(coords_ndc, H, W):
    """Inverse of `pixels_to_ndc`."""
    scale = coords_ndc.new_tensor([max(W - 1, 1), max(H - 1, 1)])
    return (1.0 - coords_ndc) * scale / 2.0


def flow_to_ndc(flow):
    """(..., H, W, 2) flow in pixels (displacement source -> target) -> target coordinates in NDC."""
    H, W = flow.shape[-3:-1]
    return pixels_to_ndc(flow + pixel_grid(H, W, flow.device), H, W)


def ndc_to_flow(coords_ndc):
    """(..., H, W, 2) target coordinates in NDC -> flow in pixels."""
    H, W = coords_ndc.shape[-3:-1]
    return ndc_to_pixels(coords_ndc, H, W) - pixel_grid(H, W, coords_ndc.device)


@torch.no_grad()
def flow_metrics(pred_coords, gt_coords, covis_masks):
    """End-point error over the covisible pixels of every pair.

    pred_coords, gt_coords: (B, S, H, W, 2) in NDC; covis_masks: (B, S, H, W) bool.
    Returns (epe, acc_5px), each a 1-d tensor over the pairs that can be evaluated: the mean end-point
    error in pixels and the percentage of pixels with an error below 5 px. Pairs without a covisible
    pixel or with a non-finite prediction are left out.
    """
    err = (ndc_to_flow(pred_coords.float()) - ndc_to_flow(gt_coords.float())).norm(dim=-1).flatten(0, 1)
    mask = covis_masks.flatten(0, 1)
    epe, acc = [], []
    for e, m in zip(err, mask):
        e = e[m]
        if e.numel() > 0 and torch.isfinite(e).all():
            epe.append(e.mean())
            acc.append((e < 5.0).float().mean() * 100)
    if not epe:
        return err.new_zeros(0), err.new_zeros(0)
    return torch.stack(epe), torch.stack(acc)


@torch.no_grad()
def save_flow_visualization(path, imgs, pairs, pred_coords, gt_coords, covis_masks, max_pairs=4):
    """Write an image grid for the first pairs of the first sample; one row per pair:
    source view | target view | pseudo ground-truth flow | predicted flow (non-covisible pixels in white).

    imgs: (B, N, 3, H, W) in [0, 1]; pairs: (B, S, 2); pred_coords, gt_coords: (B, S, H, W, 2) in NDC;
    covis_masks: (B, S, H, W).
    """
    S = min(max_pairs, pairs.shape[1])
    mask = covis_masks[0, :S, None].float()
    flows = torch.stack([ndc_to_flow(gt_coords[0, :S].float()), ndc_to_flow(pred_coords[0, :S].float())], dim=1)
    flows = torch.nan_to_num(flows.permute(0, 1, 4, 2, 3)) * mask[:, None]  # (S, 2, 2, H, W), same color scale
    colors = flow_to_image(flows.flatten(0, 1)).float().div(255).unflatten(0, (S, 2))
    colors = colors * mask[:, None] + (1 - mask[:, None])
    rows = torch.stack([imgs[0, pairs[0, :S, 0]].float(), imgs[0, pairs[0, :S, 1]].float(),
                        colors[:, 0], colors[:, 1]], dim=1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_image(rows.flatten(0, 1).cpu(), path, nrow=4, padding=4)
