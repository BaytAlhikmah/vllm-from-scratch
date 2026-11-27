import torch
from torch import nn


class Sampler(nn.Module):

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # Scale vocabulary scores by the sampling temperature.
        # logits: [batch, vocab_size], temperatures: [batch]
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))  # [batch, vocab_size]
        # Convert the scores to token probabilities.
        probs = torch.softmax(logits, dim=-1)                        # [batch, vocab_size]
        # Use exponential random values to sample one token.
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)  # [batch]
        return sample_tokens
