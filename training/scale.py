import torch
from contextlib import contextmanager
from training.loss_terms import PointLoss, inverse_depth_weights
from openvgl.utils.alignment import align_points_scale


@contextmanager
def geometry_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def fit_shared_scale(points, target, weights):
    if points.shape != target.shape or points.shape[:-1] != weights.shape:
        raise ValueError("Alignment shape mismatch")
    p, g, w = (points.double(), target.double(), weights.double())
    if not all((torch.isfinite(x).all() for x in (p, g, w))):
        raise FloatingPointError("Nonfinite shared-scale inputs")
    if not ((p[..., 2] > 0).all() and (g[..., 2] > 0).all() and (w > 0).all()):
        raise ValueError("Shared-scale fitting requires positive depths and weights")
    original = align_points_scale(p, g, w)
    z = p[..., 2]
    zg = g[..., 2]
    ratios, order = (zg / z).sort(dim=-1)
    mass = torch.gather(w * z, -1, order)
    cumulative = mass.cumsum(-1)
    threshold = cumulative[..., -1:] * 0.5
    index = torch.searchsorted(
        cumulative.contiguous(), threshold.contiguous()
    ).clamp_max(z.shape[-1] - 1)
    depth_scale = ratios.gather(-1, index).squeeze(-1)
    relative_zero = 32 * torch.finfo(torch.float32).eps
    fallback = (original <= relative_zero * depth_scale) | ~torch.isfinite(original)
    scale = torch.where(fallback, depth_scale, original)
    scale = scale.to(points.dtype)
    if not (torch.isfinite(scale).all() and (scale > 0).all()):
        raise FloatingPointError("No representable positive shared scale")
    return (
        scale,
        dict(
            fallback=fallback,
            original=original,
            depth_scale=depth_scale,
            sample_points=points.detach(),
            sample_target=target.detach(),
            sample_weights=weights.detach(),
        ),
    )


class StablePointLoss(PointLoss):

    def forward(self, pred, gt, dataset_names):
        p, g, m = (
            pred["local_points"].float(),
            gt["local_points"].float(),
            gt["valid_masks"].bool(),
        )
        weights = inverse_depth_weights(g, m)
        sampled = [
            self.sample_valid_points(x, m, self.local_align_res).contiguous()
            for x in (p, g, weights[..., None])
        ]
        s, diagnostic = fit_shared_scale(sampled[0], sampled[1], sampled[2][..., 0])
        self.last_scale_diagnostic = diagnostic
        aligned = p * s[:, None, None, None, None]
        point = (
            self.criteria_local(aligned[m].float(), g[m].float())
            * weights[m][..., None]
        ).mean()
        indices = [
            i for i, name in enumerate(dataset_names) if name in self.normal_datasets
        ]
        normal = (
            self.normal_loss(aligned[indices], g[indices], m[indices]).mean()
            if indices
            else aligned.sum() * 0
        )
        return (point + normal, dict(local_pts_loss=point, normal_loss=normal), s)
