"""Single-device embedding and output head from nano-vLLM."""
import torch
from torch import nn
import torch.nn.functional as F


class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        # Store one vector for each vocabulary token.
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))  # [vocab_size, hidden_size]

    def forward(self, x):
        # Read the vector for each token ID.
        # x: [tokens]
        return F.embedding(x, self.weight)  # [tokens, hidden_size]


class ParallelLMHead(VocabParallelEmbedding):
    def forward(self, x):
        # Calculate vocabulary scores from the last token's hidden vector.
        # x: [tokens, hidden_size]
        return F.linear(x[-1:], self.weight)  # [1, vocab_size]
