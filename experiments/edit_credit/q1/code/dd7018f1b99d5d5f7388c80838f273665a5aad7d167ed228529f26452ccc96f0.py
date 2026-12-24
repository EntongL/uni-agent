import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_minimum_kernel(input_ptr, indices_ptr, other_ptr, out_ptr,
                            input_dim, num_indices, index_dim,
                            BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    col_mask = cols < num_indices
    idx = tl.load(indices_ptr + row * num_indices + cols, mask=col_mask, other=0)
    if index_dim == 1:
        gathered = tl.load(input_ptr + row * input_dim + idx, mask=col_mask, other=0.0)
    else:
        gathered = tl.load(input_ptr + idx * input_dim + row, mask=col_mask, other=0.0)
    other = tl.load(other_ptr + row * num_indices + cols, mask=col_mask, other=0.0)
    result = tl.minimum(gathered, other)
    tl.store(out_ptr + row * num_indices + cols, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, num_indices, index_dim, other_input_dim):
        super().__init__()
        self.input_dim = input_dim
        self.num_indices = num_indices
        self.index_dim = index_dim
        self.other_input_dim = other_input_dim

    def forward(self, input_tensor, indices, other_tensor):
        out = torch.empty_like(other_tensor)
        batch_size = input_tensor.shape[0]
        grid = (batch_size,)
        _gather_minimum_kernel[grid](
            input_tensor, indices, other_tensor, out,
            self.input_dim, self.num_indices, self.index_dim,
            BLOCK=16,
        )
        return out
