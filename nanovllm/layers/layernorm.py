import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        # Store epsilon and the learned scale.
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))  # [hidden_size]

    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # Calculate the mean square in FP32.
        # x: [..., hidden_size]
        orig_dtype = x.dtype
        x = x.float()                               # [..., hidden_size]
        var = x.pow(2).mean(dim=-1, keepdim=True)   # [..., 1]
        x = x * torch.rsqrt(var + self.eps)         # [..., hidden_size]
        # Restore the data type. Apply the learned scale.
        x = x.to(orig_dtype).mul_(self.weight)      # [..., hidden_size]
        return x

    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Add the residual in FP32. Save the updated residual.
        # x: [..., hidden_size], residual: [..., hidden_size]
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())        # [..., hidden_size]
        residual = x.to(orig_dtype)                 # [..., hidden_size]
        # Normalize the sum. Apply the learned scale.
        var = x.pow(2).mean(dim=-1, keepdim=True)   # [..., 1]
        x = x * torch.rsqrt(var + self.eps)         # [..., hidden_size]
        x = x.to(orig_dtype).mul_(self.weight)      # [..., hidden_size]
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Select normalization with or without a residual.
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
