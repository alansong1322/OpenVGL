"""OpenVGL backbone (openvgl/encoder.py) with the 3D motion head (motion_head.py)."""
import torch
import torch.nn as nn

from openvgl.encoder import IMAGENET_MEAN, IMAGENET_STD, PATCH_SIZE, Backbone, load_weights

from .motion_head import MotionHead


class SceneFlowModel(nn.Module):
    def __init__(
        self,
        name="vitg",
        out_layers=(19, 27, 33, 39),
        alt_start=13,
        qknorm_start=13,
        rope_start=13,
        cat_token=True,
        use_checkpoint=True,          # gradient checkpointing of the backbone blocks
        decoder_depth=4,
        num_heads=16,
        use_global_half=True,
        frames_chunk_size_train=1,    # frames per DPT pass (memory)
        frames_chunk_size_eval=8,
        backbone_ckpt=None,           # pretrained OpenVGL backbone (only `backbone.*` keys are loaded)
        ckpt=None,                    # full model (backbone + motion head), e.g. a trained 3D scene flow model
    ):
        super().__init__()
        self.backbone = Backbone(name, out_layers, alt_start, qknorm_start, rope_start, cat_token, use_checkpoint)
        self.motion_head = MotionHead(
            dim_in=self.backbone.out_dim, patch_size=PATCH_SIZE, decoder_depth=decoder_depth, num_heads=num_heads,
            use_global_half=use_global_half, frames_chunk_size_train=frames_chunk_size_train,
            frames_chunk_size_eval=frames_chunk_size_eval)

        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        if ckpt is not None:
            load_weights(self, ckpt, tag="SceneFlowModel")
        elif backbone_ckpt is not None:
            load_weights(self, backbone_ckpt, prefix="backbone.", tag="SceneFlowModel")

    def encoder_parameters(self):
        """Parameters trained with the (smaller) backbone learning rate."""
        return self.backbone.parameters()

    def forward(self, imgs, query_idx=0):
        """imgs: (B, N, 3, H, W) in [0, 1], H and W multiples of 14; query_idx: int or (B,) frame index q.

        Returns a dict with
            motion (B, N, H, W, 3): displacement of every pixel of frame q to frame s, in the camera
                frame of q and in units of the scene scale (see train.py),
            motion_conf (B, N, H, W): confidence (>= 1).
        """
        imgs = (imgs - self.image_mean) / self.image_std
        feats = self.backbone(imgs)
        motion, conf = self.motion_head(feats, imgs, query_idx)
        return dict(motion=motion, motion_conf=conf)
