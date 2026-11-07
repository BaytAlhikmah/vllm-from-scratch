"""Uncached attention with nano-vLLM's packed-token input/output convention."""
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, q, k, v):
        result = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
            is_causal=True, scale=self.scale, enable_gqa=True)
        return result[0].transpose(0, 1)
