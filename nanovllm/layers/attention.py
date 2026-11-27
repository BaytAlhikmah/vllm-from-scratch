"""Uncached attention with nano-vLLM's packed-token input/output convention."""
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, scale):
        super().__init__()
        # Store the scale for the query-key scores.
        self.scale = scale

    def forward(self, q, k, v):
        # q: [tokens, num_heads, head_dim], k/v: [tokens, kv_heads, head_dim].
        # Reorder to [1, heads, tokens, head_dim] for PyTorch SDPA.
        q_sdpa = q.transpose(0, 1).unsqueeze(0)  # [1, num_heads, tokens, head_dim]
        k_sdpa = k.transpose(0, 1).unsqueeze(0)  # [1, kv_heads, tokens, head_dim]
        v_sdpa = v.transpose(0, 1).unsqueeze(0)  # [1, kv_heads, tokens, head_dim]
        # Apply a causal mask to block later token positions.
        result = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            is_causal=True, scale=self.scale, enable_gqa=True,
        )  # [1, num_heads, tokens, head_dim]
        # Restore the [tokens, num_heads, head_dim] layout.
        return result.squeeze(0).transpose(0, 1)  # [tokens, num_heads, head_dim]
