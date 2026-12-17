from pathlib import Path

import torch
from torch import nn
from .checkpoint import read_weights
from .backbone.dinov2 import MultiViewTransformer
from .heads.geometry import GeometryHead
from .heads.camera import TransformerCameraHead
from .utils.geometry import homogenize_points


def advance_initialization_rng(dim):
    """Preserve the seeded head initialization of the recorded training run."""
    for channels in (dim, dim, 3, 4, 2):
        torch.empty(channels, dim).uniform_()
        torch.empty(channels).uniform_()


class OpenVGL(nn.Module):
    def __init__(
        self,
        name="vitg",
        out_layers=(19, 27, 33, 39),
        alt_start=13,
        qknorm_start=13,
        rope_start=13,
        cat_token=True,
    ):
        super().__init__()
        self.backbone = MultiViewTransformer(
            name=name,
            out_layers=out_layers,
            alt_start=alt_start,
            qknorm_start=qknorm_start,
            rope_start=rope_start,
            cat_token=cat_token,
        )
        dim = {"vits": 384, "vitb": 768, "vitl": 1024, "vitg": 1536}[name]
        dim *= 2 if cat_token else 1
        self.geometry_head = GeometryHead(dim_in=dim, output_dim=3, patch_size=14)
        advance_initialization_rng(dim)
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.camera_head = TransformerCameraHead(dim)

    @classmethod
    def from_pretrained(cls, weights, *, with_confidence=True, confidence_weights=None):
        """Load a release directory or the checkpoints written by the trainers."""
        path = Path(weights)
        if path.is_dir():
            path = path / "openvgl.safetensors"
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(read_weights(path), assign=True)
        if with_confidence:
            confidence_weights = confidence_weights or path.with_name(
                "confidence.safetensors"
            )
            with torch.device("meta"):
                model.confidence_head = GeometryHead(
                    dim_in=3072, output_dim=1, patch_size=14
                )
            model.confidence_head.load_state_dict(
                read_weights(confidence_weights), assign=True
            )
        return model.eval()

    def forward(self, images):
        """RGB input in [0, 1] with shape (batch, views, 3, height, width)."""
        B, N, _, H, W = images.shape
        features, _ = self.backbone(
            (images - self.image_mean) / self.image_std, cam_token=None
        )
        with torch.autocast(device_type=images.device.type, enabled=False):
            fp32 = [(patch.float(), camera.float()) for patch, camera in features]
            raw = self.geometry_head(fp32, (H, W), B, N)
            raw = raw.permute(0, 2, 3, 1).reshape(B, N, H, W, 3)
            xy, log_depth = raw.split([2, 1], dim=-1)
            depth = log_depth.exp()
            local_points = torch.cat([xy * depth, depth], dim=-1)
        patch_tokens, camera_token = features[-1]
        poses, fov = self.camera_head(patch_tokens, camera_token, (H, W))
        with torch.autocast(device_type=images.device.type, enabled=False):
            poses = poses.float().reshape(B, N, 4, 4)
            fov = fov.float().reshape(B, N, 2)
            intrinsics = fov.new_zeros(B, N, 3, 3)
            intrinsics[..., 0, 0] = W / 2 / torch.tan(fov[..., 1] / 2).clamp_min(1e-6)
            intrinsics[..., 1, 1] = H / 2 / torch.tan(fov[..., 0] / 2).clamp_min(1e-6)
            intrinsics[..., 0, 2], intrinsics[..., 1, 2], intrinsics[..., 2, 2] = (
                W / 2,
                H / 2,
                1,
            )
            points = torch.einsum(
                "bnij,bnhwj->bnhwi", poses, homogenize_points(local_points)
            )[..., :3]
        prediction = dict(
            points=points,
            local_points=local_points,
            camera_poses=poses,
            fov=fov,
            intrinsics=intrinsics,
        )
        if hasattr(self, "confidence_head"):
            with torch.autocast(device_type=images.device.type, enabled=False):
                logits = self.confidence_head(fp32, (H, W), B, N, frames_chunk_size=2)
            prediction.update(
                depth=depth[..., 0],
                camera_to_world=poses,
                confidence=logits.reshape(B, N, H, W).sigmoid(),
            )
        return prediction
