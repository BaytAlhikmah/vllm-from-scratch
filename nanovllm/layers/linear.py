"""Single-device portions of nano-vLLM's packed linear layers."""
import torch
from torch import nn
import torch.nn.functional as F


class ColumnParallelLinear(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader

    def forward(self, x):
        return F.linear(x, self.weight)


class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(self, input_size, output_sizes):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes))

    def weight_loader(self, param, loaded_weight, loaded_shard_id):
        start = sum(self.output_sizes[:loaded_shard_id])
        param.data.narrow(0, start, self.output_sizes[loaded_shard_id]).copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    def __init__(self, hidden_size, head_size, total_num_heads, total_num_kv_heads):
        self.sizes = [total_num_heads * head_size, total_num_kv_heads * head_size,
                      total_num_kv_heads * head_size]
        super().__init__(hidden_size, sum(self.sizes))

    def weight_loader(self, param, loaded_weight, loaded_shard_id):
        index = ['q', 'k', 'v'].index(loaded_shard_id)
        param.data.narrow(0, sum(self.sizes[:index]), self.sizes[index]).copy_(loaded_weight)


class RowParallelLinear(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))

    def forward(self, x):
        return F.linear(x, self.weight)
