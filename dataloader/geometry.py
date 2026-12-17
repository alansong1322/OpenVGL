import numpy as np


def depthmap_to_camera_coordinates(depthmap, camera_intrinsics):
    """depthmap (H, W), intrinsics 3x3 -> camera-space point map (H, W, 3) and valid mask (depth > 0)."""
    camera_intrinsics = np.float32(camera_intrinsics)
    H, W = depthmap.shape
    fu, fv = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
    cu, cv = camera_intrinsics[0, 2], camera_intrinsics[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z_cam = depthmap
    x_cam = (u - cu) * z_cam / fu
    y_cam = (v - cv) * z_cam / fv
    X_cam = np.stack((x_cam, y_cam, z_cam), axis=-1).astype(np.float32)
    return X_cam, depthmap > 0.0


def depthmap_to_absolute_camera_coordinates(depthmap, camera_intrinsics, camera_pose, z_far=0, **kw):
    """-> world-space point map (H, W, 3) using the 4x4 cam2world `camera_pose`, and a valid mask."""
    X_cam, valid_mask = depthmap_to_camera_coordinates(depthmap, camera_intrinsics)
    if z_far > 0:
        valid_mask = valid_mask & (depthmap < z_far)
    R_cam2world, t_cam2world = camera_pose[:3, :3], camera_pose[:3, 3]
    X_world = np.einsum("ik, vuk -> vui", R_cam2world, X_cam) + t_cam2world[None, None, :]
    return X_world, valid_mask
