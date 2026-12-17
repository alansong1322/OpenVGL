"""OpenVGL backbone with the pairwise flow head used for pre-training.

Backbone: DINOv2 ViT (default ViT-g/14) whose blocks from `alt_start` on alternate between per-view
and cross-view (odd blocks: across all views) attention, with QK-norm and 2D RoPE from `qknorm_start` /
`rope_start` (Depth Anything 3 style). Each view's CLS token is replaced by a learned camera token at
`alt_start`. With `cat_token`, every returned layer concatenates the last per-view and the current
features (2 x 1536 channels).

Head:
  FlowHead (DPT): for a pair of views (i, j), the patch tokens of view i and the camera tokens of views
                  i and j -> for every pixel of view i, its location in view j.
"""
import torch
import torch.nn as nn

from .backbone.vision_transformer import vit_base, vit_giant2, vit_large, vit_small
from .heads.flow_head import FlowHead

EMBED_DIMS = {"vits": 384, "vitb": 768, "vitl": 1024, "vitg": 1536}
VIT_BUILDERS = {"vits": vit_small, "vitb": vit_base, "vitl": vit_large, "vitg": vit_giant2}


def _load_state(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=False)
    return state.get("model", state)


class Backbone(nn.Module):
    def __init__(self, name="vitg", out_layers=(19, 27, 33, 39), alt_start=13, qknorm_start=13, rope_start=13,
                 cat_token=True, use_checkpoint=True):
        super().__init__()
        self.out_layers = list(out_layers)
        self.pretrained = VIT_BUILDERS[name](
            img_size=518,
            patch_size=14,
            ffn_layer="swiglufused" if name == "vitg" else "mlp",
            alt_start=alt_start,
            qknorm_start=qknorm_start,
            rope_start=rope_start,
            cat_token=cat_token,
            use_checkpoint=use_checkpoint,
        )

    def forward(self, x):
        """x: (B, N, 3, H, W), ImageNet-normalized -> list of (patch tokens (B, N, hw, C), camera token (B, N, C))."""
        feats, _ = self.pretrained.get_intermediate_layers(x, self.out_layers)
        return feats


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
        ckpt=None,              # pre-trained OpenVGL (backbone + flow head): the starting point for fine-tuning
        backbone_ckpt=None,     # pre-trained OpenVGL backbone only (`backbone.*` keys); the flow head is new
        dinov2_ckpt=None,       # official DINOv2 weights, to pre-train from scratch
    ):
        super().__init__()
        self.patch_size = 14
        self.backbone = Backbone(name, out_layers, alt_start, qknorm_start, rope_start, cat_token, use_checkpoint)
        dim = EMBED_DIMS[name] * (2 if cat_token else 1)
        self.flow_head = FlowHead(dim_in=dim, patch_size=self.patch_size, output_dim=2)

        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if ckpt is not None:
            self.load(ckpt)
        elif backbone_ckpt is not None:
            self.load(backbone_ckpt, prefix="backbone.")
        elif dinov2_ckpt is not None:
            self.load_dinov2(dinov2_ckpt)
        else:
            print("[OpenVGL] no checkpoint given: the model is randomly initialized")

    def load(self, path, prefix=""):
        state = {k: v for k, v in _load_state(path).items() if k.startswith(prefix)}
        res = self.load_state_dict(state, strict=False)
        missing = [k for k in res.missing_keys if k.startswith(prefix)]
        print(f"[OpenVGL] loaded {len(state)} tensors from {path}; missing {len(missing)}, "
              f"unexpected {len(res.unexpected_keys)}")
        assert not missing, f"missing keys: {missing[:10]}"

    def load_dinov2(self, path):
        """Initialize the ViT from the official DINOv2 weights (e.g. dinov2_vitg14_pretrain.pth). The
        parameters DINOv2 does not have (camera token, QK-norm) keep their initialization."""
        res = self.backbone.pretrained.load_state_dict(_load_state(path), strict=False)
        print(f"[OpenVGL] initialized the backbone from DINOv2 weights {path}; "
              f"{len(res.missing_keys)} new parameters (e.g. {res.missing_keys[:3]}), "
              f"unexpected {res.unexpected_keys}")

    def encoder_parameters(self):
        """Parameters trained with the (smaller) backbone learning rate."""
        return self.backbone.parameters()

    def forward(self, imgs, pair_indices):
        """imgs: (B, N, 3, H, W) in [0, 1], H and W multiples of 14.
        pair_indices: (B, S, 2) view indices (i, j) of the S pairs to predict for every sample.

        Returns flow (B, S, H, W, 2): for every pixel of view i, the location of its correspondence in
        view j, in normalized coordinates (see openvgl/flow_utils.py).
        """
        H, W = imgs.shape[-2:]
        imgs = (imgs - self.image_mean) / self.image_std
        feats = self.backbone(imgs)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            feats = [(p.float(), c.float()) for p, c in feats]
            return self.flow_head(feats, pair_indices, (H, W))
