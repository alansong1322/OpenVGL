"""Camera and geometry metrics (one sequence at a time).

Pose: for all N(N-1)/2 view pairs i < j, the relative pose w2c_i @ c2w_j of prediction and ground
truth is compared: rotation error = geodesic angle, translation error = angle between the
translation directions (sign-agnostic). RRA@t / RTA@t = fraction of pairs below t degrees,
AUC@t = area under the accuracy curve of max(rotation, translation) error up to t degrees.

Geometry: the predicted world point map is aligned to the ground truth with a similarity transform
(Umeyama) over the valid pixels, both are normalized by the mean distance of the GT points to their
centroid, and
  mse        = mean L2 distance between corresponding points (the "point-map MSE" of the paper),
  acc / comp = mean nearest-neighbour distance pred -> GT / GT -> pred, cd = (acc + comp) / 2.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

from openvgl.utils.geometry import se3_inverse

THRESHOLDS = (5, 15, 30)


def rotation_error_deg(R_gt, R_pred):
    cos = ((R_gt.transpose(-1, -2) @ R_pred).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0)))


def translation_error_deg(t_gt, t_pred, eps=1e-15):
    t_gt = t_gt / (t_gt.norm(dim=-1, keepdim=True) + eps)
    t_pred = t_pred / (t_pred.norm(dim=-1, keepdim=True) + eps)
    err = torch.rad2deg(torch.arccos((t_gt * t_pred).sum(-1).clamp(-1.0, 1.0)))
    return torch.minimum(err, (180 - err).abs())   # the sign of a translation direction is ambiguous


def auc(r_err, t_err, max_threshold):
    max_err = np.maximum(r_err, t_err)
    hist, _ = np.histogram(max_err, bins=np.arange(max_threshold + 1))
    return float(np.mean(np.cumsum(hist.astype(float) / len(max_err))))


@torch.no_grad()
def pose_metrics(pred_c2w, gt_c2w):
    """pred_c2w, gt_c2w: (N, 4, 4) cam2world of one sequence."""
    N = gt_c2w.shape[0]
    i, j = torch.combinations(torch.arange(N, device=gt_c2w.device), r=2).unbind(-1)
    rel_gt = se3_inverse(gt_c2w)[i] @ gt_c2w[j]
    rel_pred = se3_inverse(pred_c2w)[i] @ pred_c2w[j]
    r_err = rotation_error_deg(rel_gt[:, :3, :3], rel_pred[:, :3, :3]).cpu().numpy()
    t_err = translation_error_deg(rel_gt[:, :3, 3], rel_pred[:, :3, 3]).cpu().numpy()
    out = {f"auc_{t}": auc(r_err, t_err, t) for t in (15, 30)}
    for t in THRESHOLDS:
        out[f"rra_{t}"] = float((r_err < t).mean())
        out[f"rta_{t}"] = float((t_err < t).mean())
    return out


def umeyama_align(A, B):
    """Similarity transform minimizing ||A - (s B R + t)||^2 (Umeyama, TPAMI'91); returns s B R + t."""
    A_bar, B_bar = A.mean(0), B.mean(0)
    H = (B - B_bar).T @ (A - A_bar)
    U, S, Vh = torch.linalg.svd(H, full_matrices=True)
    S_prime = torch.diag(torch.tensor([1.0, 1.0, torch.sign(torch.linalg.det(U @ Vh))], device=A.device))
    scale = torch.trace(torch.diag(S) @ S_prime) / torch.sum((B - B_bar) ** 2)
    R = U @ S_prime @ Vh
    t = A_bar - scale * B_bar @ R
    return scale * B @ R + t


@torch.no_grad()
def point_metrics(pred_points, gt_points, masks, chamfer=True, max_points=50000, seed=None):
    """pred_points, gt_points: (N, H, W, 3) world point maps; masks: (N, H, W) valid GT pixels."""
    valid = masks.reshape(-1) > 0.5
    pred = pred_points.reshape(-1, 3)[valid].float()
    gt = gt_points.reshape(-1, 3)[valid].float()
    pred = umeyama_align(gt, pred)

    centroid = gt.mean(0)
    scale = (gt - centroid).norm(dim=-1).mean()
    gt, pred = (gt - centroid) / scale, (pred - centroid) / scale
    mse = float((pred - gt).norm(dim=-1).mean())
    if not chamfer:
        return dict(mse=mse)

    gt_np, pred_np = gt.cpu().numpy(), pred.cpu().numpy()
    rng = np.random.default_rng(seed)
    if max_points is not None:
        if len(gt_np) > max_points:
            gt_np = gt_np[rng.choice(len(gt_np), max_points, replace=False)]
        if len(pred_np) > max_points:
            pred_np = pred_np[rng.choice(len(pred_np), max_points, replace=False)]
    acc = float(np.mean(cKDTree(gt_np).query(pred_np, k=1)[0]))
    comp = float(np.mean(cKDTree(pred_np).query(gt_np, k=1)[0]))
    return dict(mse=mse, cd=0.5 * (acc + comp), acc=acc, comp=comp)


def sequence_metrics(pred, views, seed=None, chamfer=True):
    """All metrics of one sequence (batch size 1) from the model output and the collated views."""
    gt_c2w = torch.stack([v["camera_pose"] for v in views], dim=1)[0].float()
    out = pose_metrics(pred["camera_poses"][0].float(), gt_c2w)
    gt_pts = torch.stack([v["pts3d"] for v in views], dim=1)[0]
    masks = torch.stack([v["valid_mask"] for v in views], dim=1)[0]
    out.update(point_metrics(pred["points"][0], gt_pts, masks, chamfer=chamfer, seed=seed))
    return out
