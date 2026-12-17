# Adapted from Depth Anything 3 (ByteDance, Apache-2.0).
import torch
import torch.nn as nn


class CameraHead(nn.Module):
    """MLP on the per-view camera token -> pose encoding [t (3), quaternion (4), fov_h, fov_w (2)]."""

    def __init__(self, dim_in=1536):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(dim_in, dim_in),
            nn.ReLU(),
            nn.Linear(dim_in, dim_in),
            nn.ReLU(),
        )
        self.fc_t = nn.Linear(dim_in, 3)
        self.fc_qvec = nn.Linear(dim_in, 4)
        self.fc_fov = nn.Sequential(nn.Linear(dim_in, 2), nn.ReLU())

    def forward(self, cam_token):
        """cam_token: (B, N, C) -> pose encoding (B, N, 9)."""
        B, N = cam_token.shape[:2]
        feat = self.backbone(cam_token.reshape(B * N, -1)).float()
        t = self.fc_t(feat).reshape(B, N, 3)
        q = self.fc_qvec(feat).reshape(B, N, 4)
        fov = self.fc_fov(feat).reshape(B, N, 2)
        return torch.cat([t, q, fov], dim=-1)
