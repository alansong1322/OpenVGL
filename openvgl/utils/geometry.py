import torch


def se3_inverse(T):
    """Inverse of a batch of 4x4 SE(3) matrices (..., 4, 4)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3].unsqueeze(-1)
    R_inv = R.transpose(-2, -1)
    t_inv = -torch.matmul(R_inv, t)
    bottom = torch.tensor([0, 0, 0, 1], device=T.device, dtype=T.dtype).repeat(*T.shape[:-2], 1, 1)
    return torch.cat([torch.cat([R_inv, t_inv], dim=-1), bottom], dim=-2)


def homogenize_points(points):
    """(..., 3) -> (..., 4) with a trailing 1."""
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)
