"""Plain PyTorch inference for dense Qwen3 with full attention and unscaled RoPE."""
import json
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F


def apply_rotary_emb(x, cos, sin):
    # Rotate the two feature halves. Apply the position angles.
    # x: [batch, heads, length, head_dim], cos/sin: [1, 1, length, head_dim]
    first, second = x.chunk(2, dim=-1)             # [batch, heads, length, head_dim // 2] each
    rotated = torch.cat((-second, first), dim=-1)  # [batch, heads, length, head_dim]
    return x * cos + rotated * sin                 # [batch, heads, length, head_dim]


class Qwen3Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Set the head counts and the size of each head.
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

        # Keep each checkpoint projection in a separate linear layer.
        query_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_size, config.hidden_size, bias=config.attention_bias)

        # Normalize queries and keys within each head.
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, x):
        # x: [batch, length, hidden_size]. Separate the head axis.
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim)     # [batch, length, num_heads, head_dim]
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)  # [batch, length, kv_heads, head_dim]
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)  # [batch, length, kv_heads, head_dim]
        q = self.q_norm(q).transpose(1, 2)                                        # [batch, num_heads, length, head_dim]
        k = self.k_norm(k).transpose(1, 2)                                        # [batch, kv_heads, length, head_dim]
        v = v.transpose(1, 2)                                                     # [batch, kv_heads, length, head_dim]

        # Calculate the rotary angles for positions 0 through length - 1.
        dimensions = torch.arange(0, self.head_dim, 2, device=x.device).float()   # [head_dim // 2]
        frequencies = 1.0 / (self.rope_theta ** (dimensions / self.head_dim))     # [head_dim // 2]
        positions = torch.arange(length, device=x.device).float()                 # [length]
        angles = positions[:, None] * frequencies[None, :]                        # [length, head_dim // 2]
        angles = torch.cat((angles, angles), dim=-1)                              # [length, head_dim]
        cos = angles.cos().to(q.dtype)[None, None, :, :]                          # [1, 1, length, head_dim]
        sin = angles.sin().to(q.dtype)[None, None, :, :]                          # [1, 1, length, head_dim]
        q = apply_rotary_emb(q, cos, sin)                                         # [batch, num_heads, length, head_dim]
        k = apply_rotary_emb(k, cos, sin)                                         # [batch, kv_heads, length, head_dim]

        # Apply causal attention. Share key/value heads within each query group.
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)  # [batch, num_heads, length, head_dim]

        # Combine the heads. Project back to the hidden size.
        output = output.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)  # [batch, length, query_size]
        return self.o_proj(output)                                                               # [batch, length, hidden_size]


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Create separate gate, expansion, and reduction projections.
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        # Apply the SiLU gate to the expanded features. Reduce the result.
        # x: [batch, length, hidden_size]
        gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)  # [batch, length, intermediate_size]
        return self.down_proj(gated)                              # [batch, length, hidden_size]


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Create attention, the MLP, and their input normalization layers.
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x):
        # Normalize the attention input. Add its output to the residual.
        # x: [batch, length, hidden_size]
        x = x + self.self_attn(self.input_layernorm(x))         # [batch, length, hidden_size]
        # Normalize the MLP input. Add its output to the residual.
        x = x + self.mlp(self.post_attention_layernorm(x))      # [batch, length, hidden_size]
        return x


class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Keep checkpoint names so that weights load without a name mapping.
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids):
        # Convert token IDs to vectors. Apply each decoder layer.
        # input_ids: [batch, length]
        x = self.embed_tokens(input_ids)  # [batch, length, hidden_size]
        for layer in self.layers:
            x = layer(x)                  # [batch, length, hidden_size]
        # Normalize the final hidden vectors.
        return self.norm(x)               # [batch, length, hidden_size]


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Reject configurations outside this implementation's scope.
        if config.hidden_act != 'silu' or config.use_sliding_window or config.rope_scaling is not None:
            raise ValueError('Use dense Qwen3 with SiLU, full attention, and unscaled RoPE.')

        # Create the decoder and vocabulary projection.
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids):
        # Return logits with axes [batch, tokens, vocabulary].
        # input_ids: [batch, length]
        return self.lm_head(self.model(input_ids))  # [batch, length, vocab_size]

    @classmethod
    def from_pretrained(cls, model_path, device='cpu', dtype=torch.float32):
        # Read the checkpoint configuration without a model library.
        path = Path(model_path)
        config = SimpleNamespace(**json.loads((path / 'config.json').read_text()))
        model = cls(config).to(device=device, dtype=dtype)

        # Collect checkpoint tensors. Their names match the model parameters.
        weights = {}
        for file in sorted(path.glob('*.safetensors')):
            weights.update(load_file(file))
        if config.tie_word_embeddings:
            weights['lm_head.weight'] = weights['model.embed_tokens.weight']

        # Require all parameter names and shapes to match. Select inference mode.
        model.load_state_dict(weights, strict=True)
        return model.eval()
