"""Camera + geometry training objective (following Flow3r / Pi3).

    L = L_geo + 0.1 * L_cam

Ground truth is expressed in the first camera's frame and normalized by the mean distance of the
valid points; predictions are normalized the same way.
  L_geo: depth-weighted L1 between the scale-aligned predicted and GT camera-space point maps; the
         optimal scale s is solved robustly (MoGe) and reused for the camera translations.
  L_cam: over all ordered view pairs (i, j): geodesic error of the relative rotation
         + 100 * Huber(relative translation, delta=0.1), plus 0.1 * Huber(field of view, delta=0.1).
"""
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from openvgl.utils.alignment import align_points_scale
from openvgl.utils.geometry import homogenize_points, se3_inverse


def weighted_mean(x, w=None, dim=None, keepdim=False, eps=1e-7):
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    w = w.to(x.dtype)
    return (x * w).mean(dim=dim, keepdim=keepdim) / w.mean(dim=dim, keepdim=keepdim).add(eps)


class PointLoss(nn.Module):
    def __init__(self, local_align_res=4096):
        super().__init__()
        self.local_align_res = local_align_res

    @staticmethod
    def prepare_ROE(pts, mask, target_size=4096):
        """Resample the valid points of every sample to a fixed count (nearest) for the scale solver."""
        B, N, H, W, C = pts.shape
        output = []
        for i in range(B):
            valid_pts = pts[i][mask[i]]
            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)
                # nearest interpolation: linear interpolation makes the solution unstable
                valid_pts = F.interpolate(valid_pts, size=target_size, mode='nearest')
                valid_pts = valid_pts.squeeze(0).permute(1, 0)
            else:
                valid_pts = torch.ones((target_size, C), device=valid_pts.device)
            output.append(valid_pts)
        return torch.stack(output, dim=0)

    def forward(self, pred, gt):
        pred_local_pts = pred['local_points']
        gt_local_pts = gt['local_points']
        valid_masks = gt['valid_masks'].clone()
        B, N, H, W, _ = pred_local_pts.shape

        # 1 / depth weights (depth clamped at 0.1 x its mean)
        weights = gt_local_pts[..., 2]
        weights = weights.clamp_min(0.1 * weighted_mean(weights, valid_masks, dim=(-2, -1), keepdim=True))
        weights = 1 / (weights + 1e-6)

        with torch.no_grad():
            xyz_pred = self.prepare_ROE(pred_local_pts, valid_masks, self.local_align_res).contiguous()
            xyz_gt = self.prepare_ROE(gt_local_pts, valid_masks, self.local_align_res).contiguous()
            xyz_w = self.prepare_ROE(weights[..., None], valid_masks, self.local_align_res).contiguous()[:, :, 0]
            scale = align_points_scale(xyz_pred, xyz_gt, xyz_w)
            scale[scale <= 0] *= -1

        aligned_local_pts = scale.view(B, 1, 1, 1, 1) * pred_local_pts
        loss = F.l1_loss(aligned_local_pts[valid_masks].float(), gt_local_pts[valid_masks].float(),
                         reduction='none') * weights[valid_masks].float()[..., None]
        loss = loss.mean()
        return loss, dict(local_pts_loss=loss), scale


class CameraLoss(nn.Module):
    def __init__(self, alpha=100):
        super().__init__()
        self.alpha = alpha

    @staticmethod
    def rot_ang_loss(R, Rgt, eps=1e-6):
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        cosine = (torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1) - 1) / 2
        return torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps)).mean()

    def forward(self, pred, gt, scale):
        pred_pose, gt_pose = pred['camera_poses'], gt['camera_poses']
        B, N = pred_pose.shape[:2]

        pred_pose = pred_pose.clone()
        pred_pose[..., :3, 3] *= scale.view(B, 1, 1)

        # relative poses w2c_i @ c2w_j of all ordered pairs i != j
        pred_rel = torch.matmul(se3_inverse(pred_pose).unsqueeze(2), pred_pose.unsqueeze(1))
        gt_rel = torch.matmul(se3_inverse(gt_pose).unsqueeze(2), gt_pose.unsqueeze(1))
        mask = ~torch.eye(N, dtype=torch.bool, device=pred_pose.device)
        t_pred, R_pred = pred_rel[..., :3, 3][:, mask], pred_rel[..., :3, :3][:, mask]
        t_gt, R_gt = gt_rel[..., :3, 3][:, mask], gt_rel[..., :3, :3][:, mask]

        trans_loss = F.huber_loss(t_pred, t_gt, reduction='mean', delta=0.1)
        rot_loss = self.rot_ang_loss(R_pred.reshape(-1, 3, 3), R_gt.reshape(-1, 3, 3))

        # field of view (radians); GT from the intrinsics
        H, W = pred['local_points'].shape[2:4]
        K = gt['intrinsics']
        gt_fov = torch.stack([2 * torch.atan((H / 2.0) / K[..., 1, 1].clamp(min=1e-6)),
                              2 * torch.atan((W / 2.0) / K[..., 0, 0].clamp(min=1e-6))], dim=-1)
        intr_loss = F.huber_loss(pred['fov'], gt_fov, reduction='mean', delta=0.1)

        total = self.alpha * trans_loss + rot_loss + 0.1 * intr_loss
        return total, dict(trans_loss=trans_loss, rot_loss=rot_loss, intr_loss=intr_loss)


class CamPointLoss(nn.Module):
    def __init__(self, camera_weight=0.1):
        super().__init__()
        self.point_loss = PointLoss()
        self.camera_loss = CameraLoss()
        self.camera_weight = camera_weight

    @staticmethod
    def _norm_factor(local_or_global_pts, masks):
        pts = local_or_global_pts.clone()
        pts[~masks] = 0
        B, N = pts.shape[:2]
        dist = pts.reshape(B, N, -1, 3).norm(dim=-1)
        return dist.sum(dim=[-1, -2]) / (masks.float().sum(dim=[-1, -2, -3]) + 1e-8)

    def prepare_gt(self, views):
        gt_pts = torch.stack([v['pts3d'] for v in views], dim=1)
        masks = torch.stack([v['valid_mask'] for v in views], dim=1)
        poses = torch.stack([v['camera_pose'] for v in views], dim=1)
        intrinsics = torch.stack([v['camera_intrinsics'] for v in views], dim=1)

        # express everything in the first camera's frame
        w2c0 = se3_inverse(poses[:, 0])
        gt_pts = torch.einsum('bij, bnhwj -> bnhwi', w2c0, homogenize_points(gt_pts))[..., :3]
        poses = torch.einsum('bij, bnjk -> bnik', w2c0, poses)

        # normalize by the mean distance of the valid points
        valid = masks.sum([-1, -2, -3]) > 0
        if valid.any():
            norm = self._norm_factor(gt_pts[valid], masks[valid])
            gt_pts[valid] = gt_pts[valid] / norm[..., None, None, None, None]
            poses[valid, ..., :3, 3] /= norm[..., None, None]

        local_pts = torch.einsum('bnij, bnhwj -> bnhwi', se3_inverse(poses), homogenize_points(gt_pts))[..., :3]
        return dict(local_points=local_pts, valid_masks=masks, camera_poses=poses, intrinsics=intrinsics)

    def normalize_pred(self, pred, gt):
        B = pred['local_points'].shape[0]
        norm = self._norm_factor(pred['local_points'], gt['valid_masks'])
        pred = dict(pred)
        pred['local_points'] = pred['local_points'] / norm[..., None, None, None, None]
        poses = pred['camera_poses'].clone()
        poses[..., :3, 3] /= norm.view(B, 1, 1)
        pred['camera_poses'] = poses
        return pred

    def forward(self, pred, views):
        gt = self.prepare_gt(views)
        pred = self.normalize_pred(pred, gt)
        details = {}

        point_loss, d, scale = self.point_loss(pred, gt)
        if not torch.isfinite(point_loss):
            print(f"[Warning] point loss is {point_loss.item()}, zeroing it.", flush=True)
            point_loss = torch.nan_to_num(pred['local_points']).sum() * 0.0
        details.update(d)

        camera_loss, d = self.camera_loss(pred, gt, scale)
        if not torch.isfinite(camera_loss):
            print(f"[Warning] camera loss is {camera_loss.item()}, zeroing it.", flush=True)
            camera_loss = torch.nan_to_num(pred['camera_poses']).sum() * 0.0
        details.update(d)

        loss = point_loss + self.camera_weight * camera_loss
        details = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in details.items()}
        return loss, details
