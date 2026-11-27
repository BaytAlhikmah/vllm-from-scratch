from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # Rotate feature pairs in FP32. Restore the input data type.
    # x: [tokens, heads, head_dim], cos/sin: [tokens, 1, head_dim // 2]
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)      # [tokens, heads, head_dim // 2] each
    y1 = x1 * cos - x2 * sin                        # [tokens, heads, head_dim // 2]
    y2 = x2 * cos + x1 * sin                        # [tokens, heads, head_dim // 2]
    return torch.cat((y1, y2), dim=-1).to(x.dtype)  # [tokens, heads, head_dim]


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        assert rotary_dim == head_size
        # Calculate the rotation angle for each position and frequency.
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))  # [head_dim // 2]
        t = torch.arange(max_position_embeddings, dtype=torch.float)                               # [max_pos]
        freqs = torch.einsum("i,j -> ij", t, inv_freq)                                             # [max_pos, head_dim // 2]
        # Store sine and cosine values for later model calls.
        cos = freqs.cos()                                     # [max_pos, head_dim // 2]
        sin = freqs.sin()                                     # [max_pos, head_dim // 2]
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)   # [max_pos, 1, head_dim]
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Read the rotation values for the current token positions.
        # positions: [tokens], query: [tokens, num_heads, head_dim], key: [tokens, kv_heads, head_dim]
        cos_sin = self.cos_sin_cache[positions]   # [tokens, 1, head_dim]
        cos, sin = cos_sin.chunk(2, dim=-1)       # [tokens, 1, head_dim // 2] each
        # Apply the same position rotation to queries and keys.
        query = apply_rotary_emb(query, cos, sin)  # [tokens, num_heads, head_dim]
        key = apply_rotary_emb(key, cos, sin)      # [tokens, kv_heads, head_dim]
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    # Reuse one position table across attention layers.
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
