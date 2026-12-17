"""The OpenVGL backbone, shared by every downstream task (tasks/*).

DINOv2 ViT (default ViT-g/14) whose blocks from `alt_start` on alternate between per-view (even) and
cross-view (odd: across all views) attention, with QK-norm and 2D RoPE from `qknorm_start` /
`rope_start` (Depth Anything 3 style). Each view's CLS token is replaced by a learned camera token at
`alt_start`. With `cat_token`, every returned layer concatenates the last per-view and the current
features (2 x 1536 channels for ViT-g).

Task models hold it as `self.backbone`, so its weights are always stored under `backbone.*`.
"""
import torch
import torch.nn as nn

from .backbone.vision_transformer import vit_base, vit_giant2, vit_large, vit_small

EMBED_DIMS = {"vits": 384, "vitb": 768, "vitl": 1024, "vitg": 1536}
VIT_BUILDERS = {"vits": vit_small, "vitb": vit_base, "vitl": vit_large, "vitg": vit_giant2}
PATCH_SIZE = 14
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Backbone(nn.Module):
    def __init__(self, name="vitg", out_layers=(19, 27, 33, 39), alt_start=13, qknorm_start=13, rope_start=13,
                 cat_token=True, use_checkpoint=True):
        super().__init__()
        self.out_layers = list(out_layers)
        self.embed_dim = EMBED_DIMS[name]
        self.out_dim = self.embed_dim * (2 if cat_token else 1)
        self.pretrained = VIT_BUILDERS[name](
            img_size=518,
            patch_size=PATCH_SIZE,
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


def load_weights(model, path, prefix="", tag="OpenVGL"):
    """Load the `prefix*` tensors of a .safetensors / torch checkpoint into `model` (non-strict) and
    assert that none of the model's own `prefix*` parameters is missing."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k: v for k, v in state.items() if k.startswith(prefix)}
    res = model.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if k.startswith(prefix)]
    print(f"[{tag}] loaded {len(state)} tensors from {path}; missing {len(missing)}, "
          f"unexpected {len(res.unexpected_keys)}")
    assert not missing, f"missing keys: {missing[:10]}"
    return res
