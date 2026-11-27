import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split the gate from the values. Apply the SiLU gate.
        # x: [tokens, 2 * intermediate_size]
        x, y = x.chunk(2, -1)   # [tokens, intermediate_size], [tokens, intermediate_size]
        return F.silu(x) * y    # [tokens, intermediate_size]
