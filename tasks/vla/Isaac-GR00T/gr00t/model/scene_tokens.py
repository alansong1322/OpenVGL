# SPDX-License-Identifier: Apache-2.0
"""
Frozen OpenVGL patch tokens as extra scene context for GR00T N1.5.

`scene_cfg["backbone"]` selects the scene backbone; the only one supported here is "openvgl"
(no scene_cfg reproduces stock GR00T N1.5).

For every camera view the frozen OpenVGL backbone (ViT-g/14, all views attended jointly) returns
its final-layer patch tokens (3072 wide with cat_token). They are average-pooled to a 4x4 grid
per view (3 views -> 48 tokens), mapped to GR00T's 2048-wide backbone space by a two-layer MLP
(`SceneTokenProjector`) and appended to GR00T's `backbone_features` -- see
`GR00T_N1_5.add_scene_tokens`.

Why there and not in the VLM's token stream: GR00T's recipe freezes the Eagle VLM
(`tune_llm=False`, `tune_visual=False`) and truncates it to `select_layer=12`, so tokens injected
into its input would be read by a network that cannot adapt to them. The action head consumes
`backbone_features` through a trainable self-attention block and the DiT's cross-attention, both
trained under the default `--tune-projector/--tune-diffusion-model` flags.

The OpenVGL code is the `openvgl` package at the root of the OpenVGL repository. It is put
on sys.path from this file's location (<repo>/tasks/vla/Isaac-GR00T/gr00t/model/), or from
$OPENVGL_REPO when set. Use `weights/pretrained.safetensors` prepared as described in the
repository README. Only the `backbone.*` tensors are loaded, so a backbone export also works.
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SCENE_BACKBONES = ("openvgl",)

# Environment variable that overrides `scene_cfg["checkpoint_path"]`. A trained GR00T checkpoint
# stores the backbone path it was trained with in its config.json; at evaluation time (or on
# another machine) point this at the local copy of the backbone weights instead.
SCENE_CKPT_ENV = "OPENVGL_CKPT"

# OpenVGL architecture. These knobs are not stored in the weights file, so they are restated here
# and must match the pretrained backbone.
OPENVGL_EMBED_DIM = {"vitb": 768, "vitg": 1536}
OPENVGL_ARCH = {
    "vitb": {"depth": 12, "alt_start": 4, "qknorm_start": 4, "rope_start": 4},
    "vitg": {"depth": 40, "alt_start": 13, "qknorm_start": 13, "rope_start": 13},
}
DEFAULT_MODEL_NAME = "vitg"

# <repo>/tasks/vla/Isaac-GR00T/gr00t/model/scene_tokens.py -> <repo>
_DEFAULT_OPENVGL_REPO = Path(__file__).resolve().parents[5]


def _model_name(cfg: dict) -> str:
    return cfg.get("model_name") or DEFAULT_MODEL_NAME


def _check_backbone(cfg: dict) -> None:
    backbone = cfg.get("backbone")
    if backbone not in SCENE_BACKBONES:
        raise ValueError(f"Unknown scene token backbone {backbone!r}; expected one of {SCENE_BACKBONES}")


def scene_checkpoint_path(cfg: dict) -> str:
    """The backbone weights to load: $OPENVGL_CKPT if set, else scene_cfg["checkpoint_path"]."""
    return os.environ.get(SCENE_CKPT_ENV) or cfg.get("checkpoint_path") or ""


def scene_token_dim(cfg: dict) -> int:
    """Width of the scene tokens (3072 for vitg: cat_token concatenates two 1536-wide halves).

    Needed before the backbone exists: the projector is built in `GR00T_N1_5.__init__`, while the
    backbone is only loaded on first use.
    """
    _check_backbone(cfg)
    return OPENVGL_EMBED_DIM[_model_name(cfg)] * 2


def _import_openvgl():
    repo = Path(os.environ.get("OPENVGL_REPO", _DEFAULT_OPENVGL_REPO))
    if not (repo / "openvgl" / "encoder.py").is_file():
        raise FileNotFoundError(
            f"OpenVGL repository not found at {repo}. Set $OPENVGL_REPO to its location."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from openvgl.encoder import IMAGENET_MEAN, IMAGENET_STD, Backbone, load_weights

    return Backbone, load_weights, IMAGENET_MEAN, IMAGENET_STD


class OpenVGLSceneEncoder(nn.Module):
    """Frozen OpenVGL backbone returning final-block patch tokens.

    Holds the backbone as `self.backbone`, so the weights load from the `backbone.*` keys of the
    exported file. Only the last block (39 of 40 for vitg) is requested, which is what OpenVGL's
    own heads read.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        super().__init__()
        Backbone, _, mean, std = _import_openvgl()
        if model_name not in OPENVGL_ARCH:
            raise ValueError(
                f"Unknown OpenVGL model {model_name!r}; expected one of {sorted(OPENVGL_ARCH)}"
            )
        arch = OPENVGL_ARCH[model_name]
        self.backbone = Backbone(
            name=model_name,
            out_layers=[arch["depth"] - 1],
            alt_start=arch["alt_start"],
            qknorm_start=arch["qknorm_start"],
            rope_start=arch["rope_start"],
            cat_token=True,
            use_checkpoint=False,
        )
        self.register_buffer("image_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(B, S, 3, H, W) in [0, 1] -> final-layer patch tokens (B, S, h*w, C)."""
        norm_images = (images - self.image_mean) / self.image_std
        patch_tokens, _camera_token = self.backbone(norm_images)[-1]
        return patch_tokens


def _freeze(model: nn.Module) -> nn.Module:
    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_scene_backbone(cfg: dict) -> nn.Module:
    """Build the frozen OpenVGL scene encoder and load its weights."""
    _check_backbone(cfg)
    checkpoint_path = scene_checkpoint_path(cfg)
    if not checkpoint_path:
        raise ValueError(
            "No OpenVGL backbone weights given: pass --scene-checkpoint at training time or set "
            f"${SCENE_CKPT_ENV}. A randomly initialized frozen backbone is useless."
        )
    _, load_weights, _, _ = _import_openvgl()
    model = OpenVGLSceneEncoder(_model_name(cfg))
    load_weights(model, checkpoint_path, prefix="backbone.", tag="OpenVGL scene encoder")
    return _freeze(model)


@torch.no_grad()
def extract_patch_scene_tokens(model: nn.Module, images: torch.Tensor, pool_size: int) -> torch.Tensor:
    """Run the frozen scene backbone and return its final-layer patch tokens, spatially pooled.

    Args:
        images: (B, S, 3, H, W) float in [0, 1]. S is the flattened (timestep, view) sequence;
            OpenVGL attends across it, so the views of one scene are encoded jointly.
        pool_size: side of the pooled grid per view (4 -> 16 tokens per view).

    Returns:
        (B, S * pool_size**2, D) float32.

    Dense patches would add 256 tokens per view at 224px; pooling keeps the scene context coarse.
    """
    use_amp = images.is_cuda
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device_type=images.device.type, dtype=amp_dtype, enabled=use_amp):
        patch_tokens = model(images.float())

    B, S, P, D = patch_tokens.shape
    side = int(round(P**0.5))
    if side * side != P:
        raise ValueError(
            f"Patch count {P} is not a perfect square -- image size not divisible by the patch size?"
        )
    grid = patch_tokens.reshape(B * S, side, side, D).permute(0, 3, 1, 2)  # (B*S, D, side, side)
    pooled = F.adaptive_avg_pool2d(grid.float(), output_size=(pool_size, pool_size))
    pooled = pooled.permute(0, 2, 3, 1).reshape(B, S, pool_size * pool_size, D)
    return pooled.reshape(B, S * pool_size * pool_size, D)


class SceneTokenProjector(nn.Module):
    """Two-layer MLP from the scene-token width to the backbone embedding width.

    `tok_mean` / `tok_std` standardize the input. They are identity (0 / 1) in every released
    model and are kept only so the projector's state_dict matches trained checkpoints
    (`scene_token_projector.{tok_mean,tok_std,fc1.*,fc2.*}`). They stay float32 when the module is
    cast to bfloat16.
    """

    _STAT_NAMES = ("tok_mean", "tok_std")

    def __init__(self, in_dim: int, embed_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.register_buffer("tok_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("tok_std", torch.ones(in_dim, dtype=torch.float32))
        self.fc1 = nn.Linear(in_dim, embed_dim, bias=True)
        self.fc2 = nn.Linear(embed_dim, embed_dim, bias=True)
        self.act = nn.GELU()

    def reset_parameters(self) -> None:
        """Re-initialize weights and statistics.

        Required after `PreTrainedModel.from_pretrained` when this module is not in the checkpoint
        (i.e. when fine-tuning from the base GR00T weights): HuggingFace materializes missing keys
        from the meta device without initializing them (GR00T defines no `_init_weights`), which
        would leave uninitialized memory -- NaN in practice.
        """
        device = self.fc1.weight.device
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()
        self.tok_mean = torch.zeros(self.in_dim, dtype=torch.float32, device=device)
        self.tok_std = torch.ones(self.in_dim, dtype=torch.float32, device=device)

    def forward(self, scene_tokens: torch.Tensor) -> torch.Tensor:
        # scene_tokens: (B, num_tokens, in_dim)
        x = (scene_tokens.float() - self.tok_mean) / self.tok_std
        x = self.act(self.fc1(x.to(self.fc1.weight.dtype)))
        return self.fc2(x)  # (B, num_tokens, embed_dim)

    def _apply(self, fn, *args, **kwargs):
        """Keep the statistics buffers in float32 through `.to(bfloat16)` / `.cuda()`."""
        saved = {name: getattr(self, name).clone() for name in self._STAT_NAMES}
        out = super()._apply(fn, *args, **kwargs)
        for name, value in saved.items():
            setattr(out, name, value.to(device=getattr(out, name).device, dtype=torch.float32))
        return out
