import torch
import torch.distributed as dist
import torch.nn.functional as F
from training.batch import slice_mapping
from training.loss_terms import (
    inverse_depth_weights,
    GeometryLossBase,
    RelativePoseLoss,
)
from openvgl.utils.geometry import se3_inverse
from training.scale import fit_shared_scale, StablePointLoss, geometry_precision


def effective_geometry_mean(local_sum, local_count):
    count = local_sum.detach().new_tensor(float(local_count))
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return (local_sum * (world / count.clamp_min(1)), count)


def sample_points(points, xy):
    b, n, h, w, _ = points.shape
    grid = xy.clone()
    grid[..., 0] = (grid[..., 0] + 0.5) * (2.0 / w) - 1
    grid[..., 1] = (grid[..., 1] + 0.5) * (2.0 / h) - 1
    values = F.grid_sample(
        points.reshape(b * n, h, w, 3).permute(0, 3, 1, 2),
        grid.reshape(b * n, 1, -1, 2),
        align_corners=False,
        mode="bilinear",
        padding_mode="zeros",
    )
    return values.permute(0, 2, 3, 1).reshape(b, n, -1, 3)


@torch.no_grad()
def scale_only_targets(pred, raw):
    p = pred["local_points"].float()
    xyz = torch.stack([v["scale_xyz"] for v in raw], 1).float()
    xy = torch.stack([v["scale_xy"] for v in raw], 1).float()
    valid = torch.stack([v["scale_valid"] for v in raw], 1).bool()
    if not bool((valid.sum(-1) >= 32).all()):
        raise ValueError("Scale reference requires >=32 valid cropped points/frame")
    if not torch.isfinite(xyz[valid]).all() or not (xyz[valid][:, 2] > 0).all():
        raise ValueError("Invalid scale-only reference")
    poses = torch.stack([v["camera_pose"] for v in raw], 1).float()
    poses = se3_inverse(poses[:, :1]) @ poses
    world = (
        torch.einsum("bnij,bnkj->bnki", poses[..., :3, :3], xyz)
        + poses[..., None, :3, 3]
    )
    radius = world[valid].norm(dim=-1).mean()
    if not torch.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid GT scene normalization")
    xyz = xyz / radius
    poses = poses.clone()
    poses[..., :3, 3] /= radius
    sampled = sample_points(p, xy)
    norm = sampled[valid].norm(dim=-1).mean().clamp_min(1e-08)
    if not torch.isfinite(norm):
        raise FloatingPointError("Invalid predicted reference normalization")
    sampled = sampled / norm
    weights = inverse_depth_weights(xyz.unsqueeze(2), valid.unsqueeze(2)).squeeze(2)
    chosen = torch.arange(min(4096, int(valid.sum())), device=p.device)
    chosen = chosen * int(valid.sum()) // len(chosen)
    fit_p = sampled[valid][chosen][None]
    fit_g = xyz[valid][chosen][None]
    fit_w = weights[valid][chosen][None]
    scale, diagnostic = fit_shared_scale(fit_p, fit_g, fit_w)
    gt = dict(
        local_points=torch.zeros_like(p),
        camera_poses=poses,
        intrinsics=torch.stack([v["camera_intrinsics"] for v in raw], 1).float(),
        dataset_names=raw[0]["dataset"],
    )
    return (gt, norm.detach(), scale.detach(), diagnostic)


class GeometryObjective(GeometryLossBase):

    def __init__(self, normal_datasets):
        super().__init__()
        self.point_loss = StablePointLoss(normal_datasets=normal_datasets)
        self.camera_loss = RelativePoseLoss()

    def forward(self, pred, gt_raw, **kwargs):
        with geometry_precision(), torch.autocast(
            device_type=pred["local_points"].device.type, enabled=False
        ):
            return self._forward_exact(pred, gt_raw, **kwargs)

    def _forward_exact(self, pred, gt_raw, **kwargs):
        size = pred["local_points"].shape[0]
        zero = sum(
            (pred[k].float().sum() * 0 for k in ("local_points", "camera_poses", "fov"))
        )
        geometry, cameras = (zero, zero)
        details = {
            k: zero
            for k in (
                "local_pts_loss",
                "normal_loss",
                "trans_loss",
                "rot_loss",
                "intr_loss",
            )
        }
        count = 0
        for i in range(size):
            raw = [slice_mapping(v, i, size) for v in gt_raw]
            p = {
                k: v for (k, v) in slice_mapping(pred, i, size).items() if k != "points"
            }
            if not bool(raw[0]["has_scale_reference"][0]):
                raise ValueError("Every training sequence must have a scale reference")
            supervised = bool(raw[0]["supervise_geometry"][0])
            if supervised:
                gt = self.prepare_gt(raw)
                if not bool(gt["has_geometry"][0]) or not bool(gt["valid_masks"].any()):
                    raise ValueError("Missing supervised geometry")
                q = self.normalize_pred(dict(p), gt)
                value, info, scale = self.point_loss(q, gt, gt["dataset_names"])
                geometry = geometry + value
                count += 1
                for k, v in info.items():
                    details[k] = details[k] + v
                diagnostic = self.point_loss.last_scale_diagnostic
            else:
                gt, norm, scale, diagnostic = scale_only_targets(p, raw)
                q = dict(p)
                q["local_points"] = p["local_points"].detach() / norm
                q["camera_poses"] = p["camera_poses"].clone()
                q["camera_poses"][..., :3, 3] /= norm
            if bool(raw[0]["has_camera_supervision"][0]):
                value, info = self.camera_loss(q, gt, scale, gt["dataset_names"])
                cameras = cameras + value / size
                for k, v in info.items():
                    details[k] = details[k] + v / size
        geometry, global_count = effective_geometry_mean(geometry, count)
        world = dist.get_world_size() if dist.is_initialized() else 1
        for k in ("local_pts_loss", "normal_loss"):
            details[k] = details[k] * (world / global_count.clamp_min(1))
        total = geometry + 0.1 * cameras
        if not torch.isfinite(total) or total < 0:
            raise FloatingPointError("Nonfinite/negative point-reference loss")
        details.update(
            geometry_batch_fraction=count / size,
            global_geometry_count=global_count,
            shared_scale_fraction=1.0,
            scale_only_fraction=1 - count / size,
        )
        return (total, details)
