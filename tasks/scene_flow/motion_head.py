"""3D motion head, adapted from the motion decoder of 4RC (https://github.com/Luo-Yihang/4RC).

For a query frame q, the decoder predicts the 3D displacement of every pixel of q to every frame s
of the clip in one pass:
  * queries: frame q's patch tokens, broadcast to all S frames, preceded by frame s's camera token;
  * keys / values (cross-attention): frame s's own patch tokens;
  * condition (AdaLN of the self-attention blocks): frame s's camera token.
A DPT head then regresses the per-pixel displacement (3) and a confidence (1).

Difference from 4RC: 4RC conditions the decoder on a learned *time token*. The OpenVGL backbone
has none, so the camera token of the target frame takes its place. The decoder runs once per
backbone level (4 levels) and reads only the cross-view (global-attention) half of the features.
"""
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .arc.dpt_head import DPTHead
from .arc.layers.attention import CrossAttention
from .arc.layers.block import AdaLNBlock, CrossBlock
from .arc.layers.rope import PositionGetter, RotaryPositionEmbedding2D


def _query_index(query_idx, B, device):
    """int / list / tensor -> LongTensor (B,)."""
    idx = torch.as_tensor(query_idx, device=device, dtype=torch.long).reshape(-1)
    if idx.numel() == 1 and B > 1:
        idx = idx.expand(B)
    assert idx.numel() == B, f"query_idx has {idx.numel()} entries, expected {B}"
    return idx


class MotionDecoder(nn.Module):
    """`depth` x (cross-attention block -> AdaLN self-attention block), with 2D RoPE."""

    def __init__(self, embed_dim=1536, depth=4, num_heads=16, mlp_ratio=4.0, rope_freq=100, init_values=0.01,
                 checkpoint_from_block=2):
        super().__init__()
        self.depth = depth
        self.checkpoint_from_block = checkpoint_from_block   # gradient checkpointing of blocks >= this one
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq)
        self.position_getter = PositionGetter()
        common = dict(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, proj_bias=True,
                      ffn_bias=True, init_values=init_values, qk_norm=True, rope=self.rope)
        self.cross_blocks = nn.ModuleList(
            [CrossBlock(**common, cross_attn_init_values=init_values, attn_class=CrossAttention) for _ in range(depth)])
        self.self_blocks = nn.ModuleList([AdaLNBlock(**common) for _ in range(depth)])

    def forward(self, tokens, patch_hw, query_idx):
        """tokens: (B, S, 1 + P, C) = [camera token, patch tokens] per frame -> (B, S, 1 + P, C)."""
        B, S, _, C = tokens.shape
        patches = tokens[:, :, 1:]                                    # (B, S, P, C)
        P = patches.shape[2]

        q = _query_index(query_idx, B, tokens.device)
        query_patches = torch.gather(patches, 1, q.view(B, 1, 1, 1).expand(B, 1, P, C)).expand(B, S, P, C)
        cam = tokens[:, :, :1]                                        # (B, S, 1, C): target frame's camera token
        cond = cam.flatten(0, 2)                                      # (B*S, C)
        query = torch.cat([cam, query_patches], dim=2).flatten(0, 1)  # (B*S, 1+P, C)
        kv = patches.flatten(0, 1)                                    # (B*S, P, C)

        pos_k = self.position_getter(B * S, *patch_hw, device=tokens.device) + 1
        pos_q = torch.cat([torch.zeros_like(pos_k[:, :1]), pos_k], dim=1)

        for i in range(self.depth):
            cross, selfb = self.cross_blocks[i], self.self_blocks[i]
            if self.training and i >= self.checkpoint_from_block:
                query = checkpoint(lambda x, k, p, b=cross: b(x, k, pos=p), query, kv, (pos_q, pos_k),
                                   use_reentrant=False)
                query = checkpoint(lambda x, c, p, b=selfb: b(x, cond=c, pos=p), query, cond, pos_q,
                                   use_reentrant=False)
            else:
                query = cross(query, kv, pos=(pos_q, pos_k))
                query = selfb(query, cond=cond, pos=pos_q)
        return query.view(B, S, 1 + P, C)


class MotionHead(nn.Module):
    """MotionDecoder on each of the 4 backbone levels + a shared DPT head -> dense 3D motion."""

    def __init__(self, dim_in=3072, patch_size=14, decoder_depth=4, num_heads=16, use_global_half=True,
                 dpt_features=256, frames_chunk_size_train=1, frames_chunk_size_eval=8):
        super().__init__()
        self.use_global_half = use_global_half
        self.embed_dim = dim_in // 2 if use_global_half else dim_in
        self.patch_size = patch_size
        self.frames_chunk_size_train = frames_chunk_size_train
        self.frames_chunk_size_eval = frames_chunk_size_eval
        self.motion_decoder = MotionDecoder(embed_dim=self.embed_dim, depth=decoder_depth, num_heads=num_heads)
        self.dpt = DPTHead(dim_in=self.embed_dim, patch_size=patch_size, output_dim=4, activation="inv_log",
                           conf_activation="expp1", features=dpt_features, intermediate_layer_idx=[0, 1, 2, 3])

    def forward(self, feats: Sequence[Tuple[torch.Tensor, torch.Tensor]], images, query_idx):
        """
        feats: 4 x (patch tokens (B, S, P, dim_in), camera token (B, S, dim_in)) from the backbone.
        images: (B, S, 3, H, W), only its shape is used.
        Returns motion (B, S, H, W, 3), the displacement of query-frame pixels to frame s, and its
        confidence (B, S, H, W) (>= 1).
        """
        _, _, _, H, W = images.shape
        patch_hw = (H // self.patch_size, W // self.patch_size)
        half = (lambda x: x[..., self.embed_dim:]) if self.use_global_half else (lambda x: x)

        decoded = []
        for patch_tokens, camera_token in feats[-4:]:
            tokens = torch.cat([half(camera_token).unsqueeze(2), half(patch_tokens)], dim=2)
            decoded.append(self.motion_decoder(tokens, patch_hw, query_idx))

        # as in 4RC, the decoder runs under the ambient autocast (bf16) and the DPT head in fp32
        chunk = self.frames_chunk_size_train if self.training else self.frames_chunk_size_eval
        with torch.autocast(device_type=images.device.type, dtype=torch.float32):
            motion, conf = self.dpt([d.float() for d in decoded], images=images, patch_start_idx=1,
                                    frames_chunk_size=chunk)
        return motion, conf
