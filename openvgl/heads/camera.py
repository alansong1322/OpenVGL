import torch
from torch import nn
from openvgl.layers.transformer_head import TransformerDecoder
from openvgl.layers.camera_head import CameraHead
from openvgl.layers.pos_embed import RoPE2D, PositionGetter


class CameraDecoder(nn.Module):

    def __init__(self, dim_in=3072, out_dim=1024, width=1024, heads=16, depth=5):
        super().__init__()
        self.position_getter = PositionGetter()
        self.decoder = TransformerDecoder(
            in_dim=dim_in,
            out_dim=out_dim,
            dec_embed_dim=width,
            dec_num_heads=heads,
            depth=depth,
            rope=RoPE2D(freq=100),
            use_checkpoint=True,
        )

    def forward(self, patch, camera, shape):
        B, N, tokens, dim = patch.shape
        H, W = shape
        if tokens != H // 14 * (W // 14):
            raise ValueError("Patch grid differs from image dimensions")
        hidden = torch.cat([camera.unsqueeze(-2), patch], dim=-2).reshape(
            B * N, tokens + 1, dim
        )
        positions = self.position_getter(B * N, H // 14, W // 14, patch.device) + 1
        positions = torch.cat([positions.new_zeros(B * N, 1, 2), positions], dim=1)
        return self.decoder(hidden, xpos=positions)[:, 1:]


class TransformerCameraHead(nn.Module):

    def __init__(self, dim_in=3072, width=1024, heads=16, depth=5, pose_width=512):
        super().__init__()
        self.decoder = CameraDecoder(dim_in, pose_width, width, heads, depth)
        self.output = CameraHead(dim=pose_width)
        self.fc_fov = nn.Sequential(nn.Linear(pose_width, 2), nn.ReLU())

    def forward(self, patch, camera, shape):
        hidden = self.decoder(patch, camera, shape)
        with torch.autocast(device_type=patch.device.type, enabled=False):
            hidden = hidden.float()
            for block in self.output.res_conv:
                hidden = block(hidden)
            pooled = self.output.more_mlps(hidden.mean(dim=1))
            t = self.output.fc_t(pooled)
            r = self.output.fc_rot(pooled)
            pose = self.output.convert_pose_to_4x4(hidden.shape[0], r, t, patch.device)
            return (pose, self.fc_fov(pooled))
