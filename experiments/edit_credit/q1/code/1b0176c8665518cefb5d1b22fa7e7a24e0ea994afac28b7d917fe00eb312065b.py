import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    x_ptr, out_ptr,
    num_rows, flattened_size, dim1,
    BLOCK: tl.constexpr,
):
    # each program handles one row (batch element)
    row = tl.program_id(0)
    if row >= num_rows:
        return
    # out[j] = logical_or(flat[row, j], flat[row, dim1 + j]) for j in [0, dim1)
    offs = tl.arange(0, BLOCK)
    mask = offs < dim1
    a = tl.load(x_ptr + row * flattened_size + offs, mask=mask)
    b = tl.load(x_ptr + row * flattened_size + dim1 + offs, mask=mask)
    result = (a != 0) | (b != 0)
    tl.store(out_ptr + row * dim1 + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.flattened_size = flattened_size
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        num_rows = x.shape[0]
        out = torch.empty(num_rows, self.input_dim1, dtype=torch.bool, device=x.device)
        grid = (num_rows,)
        _flatten_logical_or_kernel[grid](x, out, num_rows, self.flattened_size, self.input_dim1, BLOCK=128)
        return out
