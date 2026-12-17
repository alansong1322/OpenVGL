import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import Union
import math
from openvgl.utils.geometry import homogenize_points, se3_inverse, depth_edge


def weighted_mean(
    x: torch.Tensor,
    w: torch.Tensor = None,
    dim: Union[int, torch.Size] = None,
    keepdim: bool = False,
    eps: float = 1e-07,
) -> torch.Tensor:
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    else:
        w = w.to(x.dtype)
        return (x * w).mean(dim=dim, keepdim=keepdim) / w.mean(
            dim=dim, keepdim=keepdim
        ).add(eps)


def inverse_depth_weights(
    local_points: torch.Tensor,
    valid_masks: torch.Tensor,
    floor_ratio: float = 0.1,
    eps: float = 1e-06,
) -> torch.Tensor:
    valid_masks = valid_masks.to(dtype=torch.bool)
    depth = local_points[..., 2].abs()
    valid_depth = torch.where(valid_masks, depth, torch.zeros_like(depth))
    valid_count = valid_masks.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    mean_depth = valid_depth.sum(dim=(-2, -1), keepdim=True) / valid_count
    depth_floor = (float(floor_ratio) * mean_depth).clamp_min(float(eps))
    weights = valid_depth.clamp_min(depth_floor).add(float(eps)).reciprocal()
    return torch.where(valid_masks, weights, torch.zeros_like(weights))


def _smooth(err: torch.FloatTensor, beta: float = 0.0) -> torch.FloatTensor:
    if beta == 0:
        return err
    else:
        return torch.where(err < beta, 0.5 * err.square() / beta, err - 0.5 * beta)


def angle_diff_vec3(v1: torch.Tensor, v2: torch.Tensor, eps: float = 1e-12):
    return torch.atan2(
        torch.cross(v1, v2, dim=-1).norm(dim=-1) + eps, (v1 * v2).sum(dim=-1)
    )


class PointLoss(nn.Module):

    def __init__(self, normal_datasets, local_align_res=4096):
        super().__init__()
        self.local_align_res = local_align_res
        self.criteria_local = nn.L1Loss(reduction="none")
        self.normal_datasets = set(normal_datasets)

    def sample_valid_points(self, pts, mask, target_size=4096):
        B, N, H, W, C = pts.shape
        output = []
        for i in range(B):
            valid_pts = pts[i][mask[i]]
            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)
                valid_pts = F.interpolate(valid_pts, size=target_size, mode="nearest")
                valid_pts = valid_pts.squeeze(0).permute(1, 0)
            else:
                valid_pts = torch.ones((target_size, C), device=valid_pts.device)
            output.append(valid_pts)
        return torch.stack(output, dim=0)

    def normal_loss(self, points, gt_points, mask):
        not_edge = ~depth_edge(gt_points[..., 2], rtol=0.03)
        mask = torch.logical_and(mask, not_edge)
        leftup, rightup, leftdown, rightdown = (
            points[..., :-1, :-1, :],
            points[..., :-1, 1:, :],
            points[..., 1:, :-1, :],
            points[..., 1:, 1:, :],
        )
        upxleft = torch.cross(rightup - rightdown, leftdown - rightdown, dim=-1)
        leftxdown = torch.cross(leftup - rightup, rightdown - rightup, dim=-1)
        downxright = torch.cross(leftdown - leftup, rightup - leftup, dim=-1)
        rightxup = torch.cross(rightdown - leftdown, leftup - leftdown, dim=-1)
        gt_leftup, gt_rightup, gt_leftdown, gt_rightdown = (
            gt_points[..., :-1, :-1, :],
            gt_points[..., :-1, 1:, :],
            gt_points[..., 1:, :-1, :],
            gt_points[..., 1:, 1:, :],
        )
        gt_upxleft = torch.cross(
            gt_rightup - gt_rightdown, gt_leftdown - gt_rightdown, dim=-1
        )
        gt_leftxdown = torch.cross(
            gt_leftup - gt_rightup, gt_rightdown - gt_rightup, dim=-1
        )
        gt_downxright = torch.cross(
            gt_leftdown - gt_leftup, gt_rightup - gt_leftup, dim=-1
        )
        gt_rightxup = torch.cross(
            gt_rightdown - gt_leftdown, gt_leftup - gt_leftdown, dim=-1
        )
        mask_leftup, mask_rightup, mask_leftdown, mask_rightdown = (
            mask[..., :-1, :-1],
            mask[..., :-1, 1:],
            mask[..., 1:, :-1],
            mask[..., 1:, 1:],
        )
        mask_upxleft = mask_rightup & mask_leftdown & mask_rightdown
        mask_leftxdown = mask_leftup & mask_rightdown & mask_rightup
        mask_downxright = mask_leftdown & mask_rightup & mask_leftup
        mask_rightxup = mask_rightdown & mask_leftup & mask_leftdown
        MIN_ANGLE, MAX_ANGLE, BETA_RAD = (
            math.radians(1),
            math.radians(90),
            math.radians(3),
        )
        loss = (
            mask_upxleft
            * _smooth(
                angle_diff_vec3(upxleft, gt_upxleft).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
            + mask_leftxdown
            * _smooth(
                angle_diff_vec3(leftxdown, gt_leftxdown).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
            + mask_downxright
            * _smooth(
                angle_diff_vec3(downxright, gt_downxright).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
            + mask_rightxup
            * _smooth(
                angle_diff_vec3(rightxup, gt_rightxup).clamp(MIN_ANGLE, MAX_ANGLE),
                beta=BETA_RAD,
            )
        )
        loss = loss.mean() / (4 * max(points.shape[-3:-1]))
        return loss


class RelativePoseLoss(nn.Module):

    def __init__(self, alpha=100):
        super().__init__()
        self.alpha = alpha

    def rot_ang_loss(self, R, Rgt, eps=1e-06):
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
        cosine = (trace - 1) / 2
        R_err = torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps))
        return R_err.mean()

    def forward(self, pred, gt, scale, dataset_names):
        pred_pose = pred["camera_poses"]
        gt_pose = gt["camera_poses"]
        gt_intrinsics = gt["intrinsics"]
        B, N, _, _ = pred_pose.shape
        pred_pose_align = pred_pose.clone()
        pred_pose_align[..., :3, 3] *= scale.view(B, 1, 1)
        pred_w2c = se3_inverse(pred_pose_align)
        gt_w2c = se3_inverse(gt_pose)
        pred_w2c_exp = pred_w2c.unsqueeze(2)
        pred_pose_exp = pred_pose_align.unsqueeze(1)
        gt_w2c_exp = gt_w2c.unsqueeze(2)
        gt_pose_exp = gt_pose.unsqueeze(1)
        pred_rel_all = torch.matmul(pred_w2c_exp, pred_pose_exp)
        gt_rel_all = torch.matmul(gt_w2c_exp, gt_pose_exp)
        mask = ~torch.eye(N, dtype=torch.bool, device=pred_pose.device)
        t_pred = pred_rel_all[..., :3, 3][:, mask, ...]
        R_pred = pred_rel_all[..., :3, :3][:, mask, ...]
        t_gt = gt_rel_all[..., :3, 3][:, mask, ...]
        R_gt = gt_rel_all[..., :3, :3][:, mask, ...]
        trans_loss = F.huber_loss(t_pred, t_gt, reduction="mean", delta=0.1)
        rot_loss = self.rot_ang_loss(R_pred.reshape(-1, 3, 3), R_gt.reshape(-1, 3, 3))
        pred_fov = pred["fov"]
        H, W = pred["local_points"].shape[2:4]
        gt_fov_h = 2 * torch.atan(H / 2.0 / gt_intrinsics[..., 1, 1].clamp(min=1e-06))
        gt_fov_w = 2 * torch.atan(W / 2.0 / gt_intrinsics[..., 0, 0].clamp(min=1e-06))
        gt_fov = torch.stack([gt_fov_h, gt_fov_w], dim=-1)
        intr_loss = F.huber_loss(pred_fov, gt_fov, reduction="mean", delta=0.1)
        total_loss = self.alpha * trans_loss + rot_loss + 0.1 * intr_loss
        return (
            total_loss,
            dict(trans_loss=trans_loss, rot_loss=rot_loss, intr_loss=intr_loss),
        )


class GeometryLossBase(nn.Module):

    def prepare_gt(self, gt):
        gt_pts = torch.stack([view["pts3d"] for view in gt], dim=1)
        masks = torch.stack([view["valid_mask"] for view in gt], dim=1)
        poses = torch.stack([view["camera_pose"] for view in gt], dim=1)
        intrinsics = torch.stack([view["camera_intrinsics"] for view in gt], dim=1)
        B, N, H, W, _ = gt_pts.shape
        geometry_value = gt[0].get("has_geometry", True)
        if isinstance(geometry_value, torch.Tensor):
            has_geometry = geometry_value.to(
                device=gt_pts.device, dtype=torch.bool
            ).reshape(B)
        elif isinstance(geometry_value, (list, tuple)):
            has_geometry = torch.as_tensor(
                geometry_value, device=gt_pts.device, dtype=torch.bool
            ).reshape(B)
        else:
            has_geometry = torch.full(
                (B,), bool(geometry_value), device=gt_pts.device, dtype=torch.bool
            )
        camera_value = gt[0].get("has_camera_supervision", True)
        if isinstance(camera_value, torch.Tensor):
            has_camera_supervision = camera_value.to(
                device=gt_pts.device, dtype=torch.bool
            ).reshape(B)
        elif isinstance(camera_value, (list, tuple)):
            has_camera_supervision = torch.as_tensor(
                camera_value, device=gt_pts.device, dtype=torch.bool
            ).reshape(B)
        else:
            has_camera_supervision = torch.full(
                (B,), bool(camera_value), device=gt_pts.device, dtype=torch.bool
            )
        w2c_target = se3_inverse(poses[:, 0])
        gt_pts = torch.einsum(
            "bij, bnhwj -> bnhwi", w2c_target, homogenize_points(gt_pts)
        )[..., :3]
        poses = torch.einsum("bij, bnjk -> bnik", w2c_target, poses)
        camera_only_batch = ~has_geometry
        if camera_only_batch.any():
            camera_centers = poses[camera_only_batch, :, :3, 3]
            center_differences = camera_centers.unsqueeze(2) - camera_centers.unsqueeze(
                1
            )
            pairwise_squared_baselines = center_differences.square().sum(-1)
            pair_mask = ~torch.eye(N, dtype=torch.bool, device=poses.device)
            trajectory_scale = (
                pairwise_squared_baselines[:, pair_mask].mean(dim=-1).sqrt()
            )
            valid_scale = torch.isfinite(trajectory_scale) & (trajectory_scale > 1e-08)
            safe_scale = torch.where(
                valid_scale, trajectory_scale, torch.ones_like(trajectory_scale)
            )
            poses[camera_only_batch, :, :3, 3] /= safe_scale[:, None, None]
        valid_batch = has_geometry & (masks.sum([-1, -2, -3]) > 0)
        if valid_batch.sum() > 0:
            B_ = valid_batch.sum()
            all_pts = gt_pts[valid_batch].clone()
            all_pts[~masks[valid_batch]] = 0
            all_pts = all_pts.reshape(B_, N, -1, 3)
            all_dis = all_pts.norm(dim=-1)
            norm_factor = all_dis.sum(dim=[-1, -2]) / (
                masks[valid_batch].float().sum(dim=[-1, -2, -3]) + 1e-08
            )
            gt_pts[valid_batch] = (
                gt_pts[valid_batch] / norm_factor[..., None, None, None, None]
            )
            poses[valid_batch, ..., :3, 3] /= norm_factor[..., None, None]
        extrinsics = se3_inverse(poses)
        gt_local_pts = torch.einsum(
            "bnij, bnhwj -> bnhwi", extrinsics, homogenize_points(gt_pts)
        )[..., :3]
        dataset_names = gt[0]["dataset"]
        return dict(
            imgs=torch.stack([view["img"] for view in gt], dim=1),
            global_points=gt_pts,
            local_points=gt_local_pts,
            valid_masks=masks,
            camera_poses=poses,
            intrinsics=intrinsics,
            dataset_names=dataset_names,
            has_geometry=has_geometry,
            has_camera_supervision=has_camera_supervision,
        )

    def normalize_pred(self, pred, gt):
        local_points = pred["local_points"]
        camera_poses = pred["camera_poses"]
        B, N, H, W, _ = local_points.shape
        masks = gt["valid_masks"]
        geometry_batch = gt["has_geometry"] & (masks.sum(dim=(-1, -2, -3)) > 0)
        norm_factor = torch.ones(
            B, device=local_points.device, dtype=local_points.dtype
        )
        if geometry_batch.any():
            all_pts = local_points[geometry_batch].clone()
            geometry_masks = masks[geometry_batch]
            all_pts[~geometry_masks] = 0
            all_pts = all_pts.reshape(all_pts.shape[0], N, -1, 3)
            all_dis = all_pts.norm(dim=-1)
            norm_factor[geometry_batch] = (
                all_dis.sum(dim=[-1, -2])
                / (geometry_masks.float().sum(dim=[-1, -2, -3]) + 1e-08)
            ).clamp_min(1e-08)
        local_points = local_points / norm_factor[..., None, None, None, None]
        if "points" in pred and pred["points"] is not None:
            pred["points"] /= norm_factor[..., None, None, None, None]
        camera_poses_normalized = camera_poses.clone()
        camera_poses_normalized[..., :3, 3] /= norm_factor.view(B, 1, 1)
        pred["local_points"] = local_points
        pred["camera_poses"] = camera_poses_normalized
        return pred
