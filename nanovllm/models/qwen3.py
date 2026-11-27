import torch
from torch import nn
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        # Set the query and key/value head dimensions.
        self.total_num_heads = num_heads
        self.num_heads = self.total_num_heads
        self.total_num_kv_heads = num_kv_heads
        self.num_kv_heads = self.total_num_kv_heads
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        assert not qkv_bias, "Use dense Qwen3 without attention bias."

        # Store the query, key, and value weights together.
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
        )
        # Map the combined heads back to the hidden dimension.
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
        )
        # Create the rotary position table and attention layers.
        assert rope_scaling is None, "Commit 0 uses the unscaled Qwen3 checkpoint."
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(self.scaling)
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # positions: [tokens], hidden_states: [tokens, hidden_size]
        # Calculate queries, keys, and values with one projection.
        qkv = self.qkv_proj(hidden_states)                                      # [tokens, q_size + 2 * kv_size]
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # [tokens, q_size], [tokens, kv_size], [tokens, kv_size]
        # Separate the head and feature axes.
        q = q.view(-1, self.num_heads, self.head_dim)      # [tokens, num_heads, head_dim]
        k = k.view(-1, self.num_kv_heads, self.head_dim)   # [tokens, kv_heads, head_dim]
        v = v.view(-1, self.num_kv_heads, self.head_dim)   # [tokens, kv_heads, head_dim]
        # Normalize queries and keys. Apply their token positions.
        q = self.q_norm(q)                                 # [tokens, num_heads, head_dim]
        k = self.k_norm(k)                                 # [tokens, kv_heads, head_dim]
        q, k = self.rotary_emb(positions, q, k)            # [tokens, num_heads, head_dim], [tokens, kv_heads, head_dim]
        # Read values through attention. Combine the head outputs.
        o = self.attn(q, k, v)                             # [tokens, num_heads, head_dim]
        output = self.o_proj(o.flatten(1, -1))             # [tokens, hidden_size]
        return output


class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        # Store the gate and expansion weights together.
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
        )
        # Map the expanded features back to the hidden dimension.
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        # Expand the features. Apply the gate. Reduce the features.
        # x: [tokens, hidden_size]
        gate_up = self.gate_up_proj(x)   # [tokens, 2 * intermediate_size]
        x = self.act_fn(gate_up)         # [tokens, intermediate_size]
        x = self.down_proj(x)            # [tokens, hidden_size]
        return x


class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        # Create attention, the MLP, and their normalization layers.
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [tokens], hidden_states/residual: [tokens, hidden_size]
        # Add the residual, if present. Normalize the attention input.
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states  # [tokens, hidden_size] each
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)       # [tokens, hidden_size] each
        # Apply attention to the current token inputs.
        hidden_states = self.self_attn(positions, hidden_states)                          # [tokens, hidden_size]
        # Add the residual. Normalize the MLP input.
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)  # [tokens, hidden_size] each
        # Apply the MLP. Keep the residual for the next layer.
        hidden_states = self.mlp(hidden_states)                                           # [tokens, hidden_size]
        return hidden_states, residual


class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        # Create the token embeddings, decoder layers, and final normalization.
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # input_ids: [tokens], positions: [tokens]
        # Convert token IDs to hidden vectors.
        hidden_states = self.embed_tokens(input_ids)                     # [tokens, hidden_size]
        residual = None
        # Pass the vectors and residual through each decoder layer.
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)  # [tokens, hidden_size] each
        # Add the final residual. Normalize the result.
        hidden_states, _ = self.norm(hidden_states, residual)            # [tokens, hidden_size]
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    # Map checkpoint weights to the combined projection weights.
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        # Create the model and vocabulary projection.
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        # Share embedding weights when the configuration requires it.
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # Calculate hidden vectors for the supplied tokens.
        # input_ids: [tokens], positions: [tokens]
        return self.model(input_ids, positions)  # [tokens, hidden_size]

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # Convert the last hidden vector to vocabulary scores.
        # hidden_states: [tokens, hidden_size]
        return self.lm_head(hidden_states)  # [1, vocab_size]
