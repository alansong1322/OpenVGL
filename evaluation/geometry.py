"""Point-map evaluation using the Pi3 similarity and rigid alignment protocol."""

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .preprocessing import transform_depth, transform_intrinsics


def unproject(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    camera_pose_c2w: np.ndarray,
) -> np.ndarray:
    height, width = depth.shape
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float64)
    rays = pixels @ np.linalg.inv(intrinsic).T
    camera_points = rays * depth[..., None]
    rotation = camera_pose_c2w[:3, :3]
    translation = camera_pose_c2w[:3, 3]
    points_world = camera_points @ rotation.T + translation
    return points_world.astype(np.float32)


def umeyama(X, Y):
    """
    Estimates the Sim(3) transformation between `X` and `Y` point sets.

    Estimates c, R and t such as c * R @ X + t ~ Y.

    Parameters
    ----------
    X : numpy.array
        (m, n) shaped numpy array. m is the dimension of the points,
        n is the number of points in the point set.
    Y : numpy.array
        (m, n) shaped numpy array. Indexes should be consistent with `X`.
        That is, Y[:, i] must be the point corresponding to X[:, i].

    Returns
    -------
    c : float
        Scale factor.
    R : numpy.array
        (3, 3) shaped rotation matrix.
    t : numpy.array
        (3, 1) shaped translation vector.
    """
    mu_x = X.mean(axis=1).reshape(-1, 1)
    mu_y = Y.mean(axis=1).reshape(-1, 1)
    var_x = np.square(X - mu_x).sum(axis=0).mean()
    cov_xy = ((Y - mu_y) @ (X - mu_x).T) / X.shape[1]
    U, D, VH = np.linalg.svd(cov_xy)
    S = np.eye(X.shape[0])
    if np.linalg.det(U) * np.linalg.det(VH) < 0:
        S[-1, -1] = -1
    c = np.trace(np.diag(D) @ S) / var_x
    R = U @ S @ VH
    t = mu_y - c * R @ mu_x
    return c, R, t


def reference_points(depths, intrinsics, poses, plans):
    points, masks = [], []
    for depth, k, pose, plan in zip(depths, intrinsics, poses, plans):
        z, mask = transform_depth(depth, np.isfinite(depth) & (depth > 0), plan)
        points.append(unproject(z, transform_intrinsics(k, plan), pose))
        masks.append(mask)
    return np.stack(points), np.stack(masks)


def geometry_metrics(predicted, target, mask):
    """Align all valid corresponding pixels jointly, then score in scene units."""
    scale, rotation, translation = umeyama(predicted[mask].T, target[mask].T)
    aligned = scale * np.einsum("nhwj,ij->nhwi", predicted, rotation) + translation.T
    p = aligned[mask]
    g = target[mask].astype(np.float64)
    registration = o3d.pipelines.registration
    transform = registration.registration_icp(
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)),
        o3d.geometry.PointCloud(o3d.utility.Vector3dVector(g)),
        0.1,
        np.eye(4),
        registration.TransformationEstimationPointToPoint(),
    ).transformation
    p = p @ transform[:3, :3].T + transform[:3, 3]
    radius = np.linalg.norm(g - g.mean(axis=0), axis=1).mean()
    mse = np.mean(np.sum((p - g) ** 2, axis=1)) / radius**2
    precision = np.mean(cKDTree(g).query(p)[0] < 0.05 * radius)
    recall = np.mean(cKDTree(p).query(g)[0] < 0.05 * radius)
    fscore = (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0
    )
    return {"MSE": float(mse), "F@5% (%)": float(100 * fscore)}
