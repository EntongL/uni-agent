import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr):
    # x is [batch, 3, 64, 64], other is [1, 64, 64], out is [batch, 1, 64, 64]
    b = tl.program_id(0)
    r = tl.program_id(1)
    # each program handles one row of 64 elements for batch b
    cols = tl.arange(0, 64)
    v0 = tl.load(x_ptr + (b * 3 + 0) * 4096 + r * 64 + cols)
    v1 = tl.load(x_ptr + (b * 3 + 1) * 4096 + r * 64 + cols)
    v2 = tl.load(x_ptr + (b * 3 + 2) * 4096 + r * 64 + cols)
    prod = v0 * v1 * v2
    prod_i = prod.to(tl.int64).to(tl.int32)
    other_vals = tl.load(other_ptr + r * 64 + cols)
    other_i = other_vals.to(tl.int64).to(tl.int32)
    result_i = prod_i ^ other_i
    tl.store(out_ptr + b * 4096 + r * 64 + cols, result_i.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 1, 64, 64), dtype=x.dtype, device=x.device)
        grid = (batch, 64)
        _prod_xor_kernel[grid](x, self.other, out)
        return out
