"""Single-device portions of nano-vLLM's packed linear layers."""
import torch
from torch import nn
import torch.nn.functional as F


# Upstream splits output features across GPUs. This version uses one GPU.
class ColumnParallelLinear(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        # Store the output-by-input weight matrix.
        self.weight = nn.Parameter(torch.empty(output_size, input_size))  # [output_size, input_size]
        # Attach the subclass loader to this parameter.
        # load_model calls it for each separate checkpoint matrix.
        self.weight.weight_loader = self.weight_loader

    def forward(self, x):
        # Apply the linear projection.
        # x: [..., input_size]
        return F.linear(x, self.weight)  # [..., output_size]


# The checkpoint stores gate_proj and up_proj separately.
# Store their rows together in gate_up_proj: [gate; up].
class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(self, input_size, output_sizes):
        # Combine the gate and expansion projections in one matrix.
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes))

    def weight_loader(self, param, loaded_weight, loaded_shard_id):
        # param: [sum(output_sizes), input_size], loaded_weight: [shard_size, input_size].
        # Select gate (0) or up (1) with loaded_shard_id.
        shard_offset = sum(self.output_sizes[:loaded_shard_id])
        shard_size = self.output_sizes[loaded_shard_id]
        # Example: sizes [4, 4] place gate at rows 0:4 and up at 4:8.
        # narrow selects output rows along dimension 0 without a copy.
        param_data = param.data.narrow(0, shard_offset, shard_size)  # [shard_size, input_size]
        # Copy the checkpoint matrix into these rows of the original parameter.
        param_data.copy_(loaded_weight)


# The checkpoint stores q_proj, k_proj, and v_proj separately.
# Store their rows together in qkv_proj: [Q; K; V].
class QKVParallelLinear(ColumnParallelLinear):
    def __init__(self, hidden_size, head_size, total_num_heads, total_num_kv_heads):
        # Reserve rows for the query, key, and value projections.
        self.sizes = [total_num_heads * head_size, total_num_kv_heads * head_size,
                      total_num_kv_heads * head_size]
        super().__init__(hidden_size, sum(self.sizes))

    def weight_loader(self, param, loaded_weight, loaded_shard_id):
        # param: [q_size + 2 * kv_size, hidden_size], loaded_weight: [shard_size, hidden_size].
        # Convert the projection name to its position: q=0, k=1, v=2.
        index = ['q', 'k', 'v'].index(loaded_shard_id)
        # Count the preceding rows. Query and key/value sizes can differ.
        shard_offset = sum(self.sizes[:index])
        shard_size = self.sizes[index]
        # Select this projection's output rows in the combined parameter.
        param_data = param.data.narrow(0, shard_offset, shard_size)  # [shard_size, hidden_size]
        # Copy into the shared view to update the original parameter.
        param_data.copy_(loaded_weight)


# Upstream splits input features across GPUs, then sums the results.
class RowParallelLinear(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        # Store the projection back to the hidden dimension.
        self.weight = nn.Parameter(torch.empty(output_size, input_size))  # [output_size, input_size]

    def forward(self, x):
        # Apply the output projection.
        # x: [..., input_size]
        return F.linear(x, self.weight)  # [..., output_size]
