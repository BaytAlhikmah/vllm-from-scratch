"""Single-device embedding and output head from nano-vLLM."""
import torch
from torch import nn
import torch.nn.functional as F


class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))

    def forward(self, x):
        return F.embedding(x, self.weight)


class ParallelLMHead(VocabParallelEmbedding):
    def forward(self, x):
        return F.linear(x[-1:], self.weight)
