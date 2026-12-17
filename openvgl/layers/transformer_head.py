from torch import nn
from torch.utils.checkpoint import checkpoint

from .block import CameraBlock


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        dec_embed_dim,
        depth,
        dec_num_heads,
        rope,
        use_checkpoint=False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.projects = nn.Linear(in_dim, dec_embed_dim)
        self.blocks = nn.ModuleList(
            [CameraBlock(dec_embed_dim, dec_num_heads, rope) for _ in range(depth)]
        )
        self.linear_out = nn.Linear(dec_embed_dim, out_dim)

    def forward(self, hidden, xpos):
        hidden = self.projects(hidden)
        for block in self.blocks:
            if self.training and self.use_checkpoint:
                hidden = checkpoint(block, hidden, xpos, use_reentrant=False)
            else:
                hidden = block(hidden, xpos)
        return self.linear_out(hidden)
