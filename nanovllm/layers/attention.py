"""Single-request KV-cached attention with nano-vLLM's packed-token layout."""
import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.utils.context import get_context


class Attention(nn.Module):
    def __init__(self, scale):
        super().__init__()
        # Store the query-key scale and start with empty per-request K/V caches.
        self.scale = scale
        self.k_cache = self.v_cache = torch.tensor([])  # [0]

    def forward(self, q, k, v):
        # q: [q_len, num_heads, head_dim], k/v: [q_len, kv_heads, head_dim].
        # q_len is prompt_len on prefill, or 1 on decode.
        # k_len is total cached tokens: prompt_len on prefill, or prev_cached_len + 1 on decode.
        is_prefill = get_context().is_prefill

        # Step 1: Update this layer's KV cache.
        if is_prefill:
            # Start a fresh cache from the prompt keys and values.
            # .contiguous() is a memory optimization: v is a view into the packed qkv tensor,
            # so copying compacts it and lets PyTorch free qkv when this layer returns.
            self.k_cache = k.contiguous()  # [prompt_len, kv_heads, head_dim]
            self.v_cache = v.contiguous()  # [prompt_len, kv_heads, head_dim]
        else:
            # Append the 1 new token's key and value to the saved history.
            assert self.k_cache.numel() > 0, "Run prefill before decode."
            self.k_cache = torch.cat([self.k_cache, k], dim=0)  # [k_len, kv_heads, head_dim]
            self.v_cache = torch.cat([self.v_cache, v], dim=0)  # [k_len, kv_heads, head_dim]

        # Step 2: Reorder axes for PyTorch SDPA to [1, heads, tokens, head_dim].
        q_sdpa = q.transpose(0, 1).unsqueeze(0)             # [1, num_heads, q_len, head_dim]
        k_sdpa = self.k_cache.transpose(0, 1).unsqueeze(0)  # [1, kv_heads, k_len, head_dim]
        v_sdpa = self.v_cache.transpose(0, 1).unsqueeze(0)  # [1, kv_heads, k_len, head_dim]

        # Step 3: Run attention against all cached keys and values.
        # Prefill uses a causal mask so prompt tokens cannot see future tokens.
        # Decode has 1 query at the end, so it attends to every cached token without a mask.
        out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            is_causal=is_prefill,
            scale=self.scale,
            enable_gqa=True,
        )  # [1, num_heads, q_len, head_dim]

        # Step 4: Remove the batch axis and restore [q_len, num_heads, head_dim].
        return out.squeeze(0).transpose(0, 1)  # [q_len, num_heads, head_dim]
