"""Export confidence-filtered RGB points in the predicted world coordinates."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _windows(image):
    return sliding_window_view(np.pad(image, 1, mode="edge"), (3, 3))


def _surface_normals(points, valid):
    """Average the normals of valid triangles around each pixel."""
    padded = np.pad(points, ((1, 1), (1, 1), (0, 0)))
    mask = np.pad(valid, 1)
    neighbors = [
        (slice(None, -2), slice(1, -1)),
        (slice(1, -1), slice(None, -2)),
        (slice(2, None), slice(1, -1)),
        (slice(1, -1), slice(2, None)),
    ]
    normals = []
    masks = []
    for first, second in zip(neighbors, neighbors[1:] + neighbors[:1]):
        triangle = np.cross(padded[first] - points, padded[second] - points)
        triangle /= np.linalg.norm(triangle, axis=-1, keepdims=True) + 1e-12
        usable = valid & mask[first] & mask[second]
        normals.append(np.where(usable[..., None], triangle, 0))
        masks.append(usable)
    normal = np.sum(normals, axis=0)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
    return normal, np.any(masks, axis=0)


def _remove_edges(points, depth, valid):
    """Discard pixels that are both depth edges (3%) and normal edges (5 degrees)."""
    normal, normal_valid = _surface_normals(points, valid)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
    neighbors = sliding_window_view(
        np.pad(normal, ((1, 1), (1, 1), (0, 0)), mode="edge"), (3, 3), axis=(0, 1)
    )
    dots = (normal[..., None, None] * neighbors).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        angles = np.where(_windows(normal_valid), np.arccos(dots), 0).max(axis=(-2, -1))
        normal_edge = np.fmax.reduce(_windows(angles), axis=(-2, -1)) > np.deg2rad(5)
        high = _windows(np.where(valid, depth, -np.inf)).max(axis=(-2, -1))
        low = _windows(np.where(valid, depth, np.inf)).min(axis=(-2, -1))
        depth_edge = (high - low) / depth > 0.03
    return valid & ~(depth_edge & normal_edge)


def point_cloud(
    images,
    depth,
    intrinsics,
    camera_to_world,
    confidence,
    threshold=0.5,
    filter_edges=False,
):
    """Backproject depth, mask points in each view, then combine them in world coordinates."""
    y, x = np.indices(depth.shape[-2:], dtype=np.float32)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    vertex_type = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices = []
    for rgb, z, k, pose, score in zip(
        images, depth, intrinsics, camera_to_world, confidence
    ):
        local = (pixels @ np.linalg.inv(k).T) * z[..., None]
        valid = np.isfinite(local).all(axis=-1) & (z > 0) & (score >= threshold)
        if filter_edges:
            valid = _remove_edges(local, z, valid)
        frame = np.empty(valid.sum(), dtype=vertex_type)
        frame["xyz"] = local[valid] @ pose[:3, :3].T + pose[:3, 3]
        frame["rgb"] = rgb[valid]
        vertices.append(frame)

    return np.concatenate(vertices)


def save_ply(
    path,
    images,
    depth,
    intrinsics,
    camera_to_world,
    confidence,
    threshold=0.5,
    filter_edges=False,
):
    vertices = point_cloud(
        images, depth, intrinsics, camera_to_world, confidence, threshold, filter_edges
    )
    count = len(vertices)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
    return count
