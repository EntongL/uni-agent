import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    xr = tl.maximum(x, 0.0)                 # torch.relu(x)
    out = tl.where(xr > 0.5, xr, xr * 2.0)  # torch.where(xr > 0.5, xr, xr * 2)
    tl.store(Y + block_offs, out, mask=mask)


def _next_pow2_ceil(v):
    return max(16, triton.next_power_of_2(int(v)))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = _next_pow2_ceil(max(1, min(n_elements, 1024)))
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_where_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
