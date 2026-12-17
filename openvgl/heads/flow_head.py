# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# DPT head adapted from VGGT / Depth-Anything-V2 to predict the flow between a pair of views.
from typing import List, Tuple

import torch
import torch.nn as nn

from .utils import create_uv_grid, position_grid_to_embed


class FlowHead(nn.Module):
    """Pairwise flow head.

    For a pair (i, j), every patch token of view i is concatenated with the camera tokens of views i
    and j and fused by an MLP. This is done for each of the 4 backbone layers; a DPT decoder
    ("Vision Transformers for Dense Prediction", https://arxiv.org/abs/2103.13413) then turns the 4
    feature maps into a dense map with `output_dim` channels at the input resolution: for every pixel
    of view i, the location of its correspondence in view j.
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 2,
        features: int = 256,
        out_channels: Tuple[int, ...] = (256, 512, 1024, 1024),
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.dim_in = dim_in
        self.output_dim = output_dim

        # fuses [camera token i, camera token j, patch token of i]
        self.mlp = nn.Sequential(
            nn.Linear(3 * dim_in, 2 * dim_in),
            nn.ReLU(),
            nn.Linear(2 * dim_in, 2 * dim_in),
            nn.ReLU(),
            nn.Linear(2 * dim_in, dim_in),
        )
        self.norm = nn.LayerNorm(dim_in)

        self.projects = nn.ModuleList([nn.Conv2d(dim_in, oc, kernel_size=1) for oc in out_channels])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
        ])

        self.scratch = nn.Module()
        for i, oc in enumerate(out_channels):
            setattr(self.scratch, f"layer{i + 1}_rn", nn.Conv2d(oc, features, kernel_size=3, padding=1, bias=False))
        self.scratch.refinenet1 = FeatureFusionBlock(features)
        self.scratch.refinenet2 = FeatureFusionBlock(features)
        self.scratch.refinenet3 = FeatureFusionBlock(features)
        self.scratch.refinenet4 = FeatureFusionBlock(features, has_residual=False)
        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, kernel_size=3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, output_dim, kernel_size=1),
        )

    def forward(
        self,
        feats: List[Tuple[torch.Tensor, torch.Tensor]],
        pair_indices: torch.Tensor,
        img_shape: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            feats: 4 backbone layers, each (patch tokens (B, N, hw, C), camera token (B, N, C)).
            pair_indices: (B, S, 2) view indices (i, j) of the S pairs of every sample.
            img_shape: (H, W) of the input images.
        Returns:
            (B, S, H, W, output_dim)
        """
        H, W = img_shape
        B, S = pair_indices.shape[:2]

        out = []
        for layer, (patch_tokens, camera_tokens) in enumerate(feats):
            x = self._fuse_pair(patch_tokens, camera_tokens, pair_indices, img_shape)  # (B*S, C, ph, pw)
            x = self.projects[layer](x)
            x = self._apply_pos_embed(x, W, H)
            out.append(self.resize_layers[layer](x))

        x = self._dpt_fuse(out)
        x = custom_interpolate(x, (H, W), mode="bilinear", align_corners=True)
        x = self._apply_pos_embed(x, W, H)
        x = self.scratch.output_conv2(x)  # (B*S, output_dim, H, W)
        return x.permute(0, 2, 3, 1).reshape(B, S, H, W, self.output_dim)

    def _fuse_pair(self, patch_tokens, camera_tokens, pair_indices, img_shape):
        H, W = img_shape
        B, S = pair_indices.shape[:2]
        hw = patch_tokens.shape[2]
        patch_h, patch_w = H // self.patch_size, W // self.patch_size
        assert hw == patch_h * patch_w, (hw, patch_h, patch_w)

        batch_idx = torch.arange(B, device=pair_indices.device).unsqueeze(1).expand(B, S)
        idx_i, idx_j = pair_indices[..., 0], pair_indices[..., 1]
        patch_i = patch_tokens[batch_idx, idx_i]  # (B, S, hw, C)
        cam_i = camera_tokens[batch_idx, idx_i].unsqueeze(2).expand(-1, -1, hw, -1)
        cam_j = camera_tokens[batch_idx, idx_j].unsqueeze(2).expand(-1, -1, hw, -1)

        x = torch.cat([cam_i, cam_j, patch_i], dim=-1).reshape(B * S, hw, 3 * self.dim_in)
        x = self.norm(self.mlp(x))
        return x.transpose(1, 2).reshape(B * S, self.dim_in, patch_h, patch_w)

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        patch_h, patch_w = x.shape[-2:]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1]) * ratio
        return x + pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)

    def _dpt_fuse(self, features: List[torch.Tensor]) -> torch.Tensor:
        layer_1, layer_2, layer_3, layer_4 = features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        out = self.scratch.refinenet1(out, layer_1_rn)
        return self.scratch.output_conv1(out)


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.activation(x))
        out = self.conv2(self.activation(out))
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True) -> None:
        super().__init__()
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features)
        self.resConfUnit2 = ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, kernel_size=1)

    def forward(self, *xs: torch.Tensor, size=None) -> torch.Tensor:
        output = xs[0]
        if self.has_residual:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        kwargs = {"scale_factor": 2} if size is None else {"size": size}
        output = custom_interpolate(output, **kwargs, mode="bilinear", align_corners=True)
        return self.out_conv(output)


def custom_interpolate(x, size=None, scale_factor=None, mode="bilinear", align_corners=True):
    """nn.functional.interpolate, chunked over the batch to stay below its INT_MAX element limit."""
    if size is None:
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    INT_MAX = 1610612736
    num_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if num_elements > INT_MAX:
        chunks = torch.chunk(x, chunks=(num_elements // INT_MAX) + 1, dim=0)
        return torch.cat(
            [nn.functional.interpolate(c, size=size, mode=mode, align_corners=align_corners) for c in chunks], dim=0
        ).contiguous()
    return nn.functional.interpolate(x, size=size, mode=mode, align_corners=align_corners)
