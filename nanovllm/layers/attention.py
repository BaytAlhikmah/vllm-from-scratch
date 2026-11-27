"""Single-request KV-cached attention using upstream FlashAttention kernels."""
import torch
from torch import nn
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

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
        context = get_context()

        if context.is_prefill:
            # Start a fresh contiguous cache from the prompt keys and values.
            # .contiguous() is a memory optimization: v is a view into the packed qkv tensor,
            # so copying compacts it and lets PyTorch free qkv when this layer returns.
            self.k_cache = k.contiguous()  # [prompt_len, kv_heads, head_dim]
            self.v_cache = v.contiguous()  # [prompt_len, kv_heads, head_dim]
            # Run FlashAttention directly on packed [tokens, heads, head_dim] tensors.
            # cu_seqlens_q and cu_seqlens_k mark sequence boundaries ([0, prompt_len] for 1 request).
            o = flash_attn_varlen_func(
                q,
                self.k_cache,
                self.v_cache,
                max_seqlen_q=context.max_seqlen_q,
                cu_seqlens_q=context.cu_seqlens_q,  # [2]
                max_seqlen_k=context.max_seqlen_k,
                cu_seqlens_k=context.cu_seqlens_k,  # [2]
                softmax_scale=self.scale,
                causal=True,
            )  # [prompt_len, num_heads, head_dim]
        else:
            # Append the 1 new token's key and value to the saved contiguous history.
            assert self.k_cache.numel() > 0, "Run prefill before decode."
            self.k_cache = torch.cat([self.k_cache, k], dim=0)  # [k_len, kv_heads, head_dim]
            self.v_cache = torch.cat([self.v_cache, v], dim=0)  # [k_len, kv_heads, head_dim]
            # flash_attn_with_kvcache expects [batch, seqlen, heads, head_dim].
            # Unlike PyTorch SDPA, FlashAttention aligns causal=True to the bottom-right,
            # so a 1-token query at the end attends to all cache_seqlens cached tokens.
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),                      # [1, 1, num_heads, head_dim]
                self.k_cache.unsqueeze(0),           # [1, k_len, kv_heads, head_dim]
                self.v_cache.unsqueeze(0),           # [1, k_len, kv_heads, head_dim]
                cache_seqlens=context.context_lens,  # [1]
                softmax_scale=self.scale,
                causal=True,
            )  # [1, 1, num_heads, head_dim]
            o = o.squeeze(1)  # [1, num_heads, head_dim]

        return o  # [q_len, num_heads, head_dim]
