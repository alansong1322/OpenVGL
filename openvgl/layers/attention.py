import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class Attention(nn.Module):
    def __init__(self, dim, num_heads, rope):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = rope

    def forward(self, x, positions):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, dim // self.num_heads
        )
        query, key, value = qkv.transpose(1, 3).unbind(2)
        query, key = self.rope(query, positions), self.rope(key, positions)
        if self.training or query.is_cuda:
            kernels = (
                SDPBackend.FLASH_ATTENTION
                if query.is_cuda and query.dtype == torch.bfloat16
                else [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]
            )
            with sdpa_kernel(kernels):
                out = scaled_dot_product_attention(query, key, value)
        else:
            out = scaled_dot_product_attention(query, key, value)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))
