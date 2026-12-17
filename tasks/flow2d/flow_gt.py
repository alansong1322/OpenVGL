"""Ground-truth 2D flow and covisibility of an image pair, from depth maps and camera poses.

For source view i and target view j:
1. project view i's world points into view j -> flow = projected pixel - source pixel (in pixels);
2. bilinearly sample view j's depth at the projected location;
3. lift that sample back to 3D and re-project it into view i. The pixel is covisible
   (`non_occluded_mask`) when the round-trip error is below `reproj_thresh` pixels.

Supervision masks (UFM semantics):
    non_occluded_mask            where the flow is supervised (and the covisibility label is 1)
    occlusion_supervision_mask   where the covisibility label is known: valid source depth, and the pixel
                                 either leaves view j or lands on valid depth of view j
    fov_mask                     pixels that project inside view j (covisible or occluded)
"""
import torch

from openvgl.utils.geometry import se3_inverse


def _transform(points, T):
    """(B, H, W, 3) points, (B, 4, 4) transform."""
    return torch.einsum("bij,bhwj->bhwi", T[:, :3, :3], points) + T[:, None, None, :3, 3]


def _project(points, K, eps=1e-8):
    z = points[..., 2]
    x = K[:, 0, 0, None, None] * points[..., 0] / (z + eps) + K[:, 0, 2, None, None]
    y = K[:, 1, 1, None, None] * points[..., 1] / (z + eps) + K[:, 1, 2, None, None]
    return x, y, z


def bilinear_sample_depth(depth, valid, x, y):
    """Sample (B, H, W) depth at float pixel coordinates (B, H, W); a sample is valid only if all four
    neighbours are valid and finite."""
    B, H, W = depth.shape
    x = x.clamp(0, W - 1)
    y = y.clamp(0, H - 1)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    wx, wy = x - x0.to(x.dtype), y - y0.to(y.dtype)
    depth_flat, valid_flat = depth.reshape(B, -1), valid.reshape(B, -1)

    def gather(r, c):
        idx = (r * W + c).reshape(B, -1)
        return depth_flat.gather(1, idx).view(B, H, W), valid_flat.gather(1, idx).view(B, H, W)

    d00, m00 = gather(y0, x0)
    d10, m10 = gather(y0, x1)
    d01, m01 = gather(y1, x0)
    d11, m11 = gather(y1, x1)
    sampled = (d00 * (1 - wx) + d10 * wx) * (1 - wy) + (d01 * (1 - wx) + d11 * wx) * wy
    finite = torch.isfinite(d00) & torch.isfinite(d01) & torch.isfinite(d10) & torch.isfinite(d11) & torch.isfinite(sampled)
    return sampled, m00 & m01 & m10 & m11 & finite


@torch.no_grad()
def directed_flow(source, target, reproj_thresh=5.0, min_covisible_ratio=0.0, eps=1e-8):
    """source / target: collated views with pts3d (B, H, W, 3) world, depthmap / valid_mask (B, H, W),
    camera_pose (B, 4, 4) cam2world, camera_intrinsics (B, 3, 3).
    Returns flow (B, 2, H, W) in pixels and the three (B, H, W) masks."""
    pts = source["pts3d"].float()
    B, H, W, _ = pts.shape
    src_valid, tgt_valid = source["valid_mask"].bool(), target["valid_mask"].bool()
    K_src, K_tgt = source["camera_intrinsics"].float(), target["camera_intrinsics"].float()
    c2w_tgt = target["camera_pose"].float()
    w2c_src, w2c_tgt = se3_inverse(source["camera_pose"].float()), se3_inverse(c2w_tgt)

    ys, xs = torch.meshgrid(torch.arange(H, device=pts.device, dtype=pts.dtype),
                            torch.arange(W, device=pts.device, dtype=pts.dtype), indexing="ij")
    xs, ys = xs.expand(B, -1, -1), ys.expand(B, -1, -1)

    # 1. source points -> target pixels
    x_t, y_t, z_t = _project(_transform(pts, w2c_tgt), K_tgt, eps)
    fov_mask = (z_t > eps) & (x_t >= 0) & (x_t <= W - 1) & (y_t >= 0) & (y_t <= H - 1) & src_valid
    flow = torch.stack((x_t - xs, y_t - ys), dim=1)
    flow = torch.where(fov_mask.unsqueeze(1), flow, torch.zeros_like(flow))

    # 2. target depth at the projected location
    d_t, d_valid = bilinear_sample_depth(target["depthmap"].float(), tgt_valid, x_t, y_t)
    d_valid = d_valid & (d_t > eps)

    # 3. round trip back into the source (the depth maps store z-depth)
    cam = torch.stack(((x_t - K_tgt[:, 0, 2, None, None]) / K_tgt[:, 0, 0, None, None] * d_t,
                       (y_t - K_tgt[:, 1, 2, None, None]) / K_tgt[:, 1, 1, None, None] * d_t, d_t), dim=-1)
    x_b, y_b, z_b = _project(_transform(_transform(cam, c2w_tgt), w2c_src), K_src, eps)
    roundtrip = torch.sqrt((x_b - xs) ** 2 + (y_b - ys) ** 2)
    non_occluded = fov_mask & d_valid & (roundtrip < reproj_thresh) & (z_b > eps)
    occlusion_supervision = (src_valid & ~fov_mask) | (fov_mask & d_valid)

    # 4. optionally drop pairs with too little overlap
    if min_covisible_ratio > 0:
        keep = (non_occluded.float().mean(dim=(-2, -1)) >= min_covisible_ratio).view(B, 1, 1)
        non_occluded, occlusion_supervision, fov_mask = non_occluded & keep, occlusion_supervision & keep, fov_mask & keep

    return dict(flow=torch.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0), non_occluded_mask=non_occluded,
                fov_mask=fov_mask, occlusion_supervision_mask=occlusion_supervision)


@torch.no_grad()
def pair_targets(views, reproj_thresh=5.0, min_covisible_ratio=0.0, symmetrize=True):
    """Collated pair [view_0, view_1] -> images (B, 2, 3, H, W) and the ground truth of 0 -> 1. With
    `symmetrize`, 1 -> 0 is added and interleaved (entry 2k is a->b, 2k+1 is b->a), matching the model."""
    assert len(views) == 2, f"expected an image pair, got {len(views)} views"
    imgs = torch.stack([views[0]["img"], views[1]["img"]], dim=1)
    with torch.autocast(device_type=imgs.device.type, enabled=False):
        fwd = directed_flow(views[0], views[1], reproj_thresh, min_covisible_ratio)
        if not symmetrize:
            return imgs, fwd
        bwd = directed_flow(views[1], views[0], reproj_thresh, min_covisible_ratio)
    return imgs, {k: torch.stack((fwd[k], bwd[k]), dim=1).flatten(0, 1) for k in fwd}
