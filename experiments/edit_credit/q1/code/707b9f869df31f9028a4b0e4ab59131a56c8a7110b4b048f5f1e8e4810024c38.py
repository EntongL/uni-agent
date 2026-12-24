import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    x_ptr,
    out_ptr,
    B,
    D1,
    D2,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D1
    # flatten: x[row, :D1] -> row*D2 + offs
    a = tl.load(x_ptr + row * D2 + offs, mask=mask)
    b = tl.load(x_ptr + row * D2 + D1 + offs, mask=mask)
    # logical_or: element is nonzero in a OR nonzero in b -> 1 else 0
    res = tl.where((a != 0) | (b != 0), 1.0, 0.0)
    tl.store(out_ptr + row * D1 + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.flatten = nn.Flatten()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        B = x.shape[0]
        D2 = self.input_dim2
        D1 = self.input_dim1
        out = torch.empty((B, D1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = max(triton.next_power_of_2(D1), 16)
        _flatten_logical_or_kernel[(B,)](x, out, B, D1, D2, BLOCK_SIZE=BLOCK_SIZE)
        return out
