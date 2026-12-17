"""Export the backbone weights (`backbone.*`) of an OpenVGL checkpoint to a standalone safetensors file,
which the task training scripts load through `backbone_ckpt=`.

    python tools/export_backbone.py path/to/pytorch_model.bin backbone.safetensors
"""
import sys

import torch
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
state = torch.load(src, map_location="cpu", weights_only=False)
state = state.get("model", state)
backbone = {k: v.contiguous() for k, v in state.items() if k.startswith("backbone.")}
assert backbone, f"no backbone.* tensors in {src}"
save_file(backbone, dst)
print(f"saved {len(backbone)} tensors ({sum(v.numel() for v in backbone.values()) / 1e6:.0f}M params) to {dst}")
