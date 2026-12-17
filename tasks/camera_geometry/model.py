"""OpenVGL backbone (openvgl/encoder.py) with the camera and geometry heads.

Heads:
  PointHead (DPT): 4 backbone layers -> per-view camera-space point map, parameterized as
                   (x/z, y/z, log z).
  CameraHead (MLP): camera token of the last layer -> translation, quaternion, field of view.
"""
import torch
import torch.nn as nn

from openvgl.encoder import EMBED_DIMS, IMAGENET_MEAN, IMAGENET_STD, Backbone, load_weights
from openvgl.utils.geometry import homogenize_points
from openvgl.utils.pose_enc import pose_encoding_to_extri_intri

from .heads.camera_head import CameraHead
from .heads.point_head import PointHead


class OpenVGL(nn.Module):
    def __init__(
        self,
        name="vitg",
        out_layers=(19, 27, 33, 39),
        alt_start=13,
        qknorm_start=13,
        rope_start=13,
        cat_token=True,
        use_checkpoint=True,    # gradient checkpointing of the backbone blocks
        backbone_ckpt=None,     # pretrained OpenVGL backbone (only `backbone.*` keys are loaded)
        ckpt=None,              # full model (backbone + heads), e.g. a trained camera & geometry model
    ):
        super().__init__()
        self.patch_size = 14
        self.backbone = Backbone(name, out_layers, alt_start, qknorm_start, rope_start, cat_token, use_checkpoint)
        dim = EMBED_DIMS[name] * (2 if cat_token else 1)
        self.point_head = PointHead(dim_in=dim, output_dim=3, patch_size=self.patch_size)
        self.camera_head = CameraHead(dim_in=dim)

        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        if ckpt is not None:
            self.load(ckpt)
        elif backbone_ckpt is not None:
            self.load(backbone_ckpt, prefix="backbone.")

    def load(self, path, prefix=""):
        load_weights(self, path, prefix)

    def encoder_parameters(self):
        """Parameters trained with the (smaller) backbone learning rate."""
        return self.backbone.parameters()

    def forward(self, imgs):
        """imgs: (B, N, 3, H, W) in [0, 1], H and W multiples of 14.

        Returns a dict with
            local_points (B, N, H, W, 3): camera-space point maps,
            camera_poses (B, N, 4, 4): cam2world (OpenCV), up to a global similarity,
            points (B, N, H, W, 3): world point maps (local points mapped by the poses),
            intrinsics (B, N, 3, 3), fov (B, N, 2) [fov_h, fov_w] in radians.
        """
        B, N, _, H, W = imgs.shape
        imgs = (imgs - self.image_mean) / self.image_std
        feats = self.backbone(imgs)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            feats = [(p.float(), c.float()) for p, c in feats]

            ret = self.point_head(feats, (H, W), B, N).permute(0, 2, 3, 1).reshape(B, N, H, W, 3)
            xy, log_z = ret.split([2, 1], dim=-1)
            z = torch.exp(log_z)
            local_points = torch.cat([xy * z, z], dim=-1)

            pose_enc = self.camera_head(feats[-1][1])
            c2w, intrinsics = pose_encoding_to_extri_intri(pose_enc, (H, W))
            bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=c2w.device, dtype=c2w.dtype).expand(B, N, 1, 4)
            camera_poses = torch.cat([c2w, bottom], dim=2)

            points = torch.einsum("bnij, bnhwj -> bnhwi", camera_poses, homogenize_points(local_points))[..., :3]

        return dict(points=points, local_points=local_points, camera_poses=camera_poses,
                    intrinsics=intrinsics, fov=pose_enc[..., 7:9])
