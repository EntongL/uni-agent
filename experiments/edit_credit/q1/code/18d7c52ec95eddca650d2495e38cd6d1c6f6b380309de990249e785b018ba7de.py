import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x1, x2, out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    a = tl.load(x1 + row * N + cols, mask=mask, other=1.0)
    b = tl.load(x2 + row * N + cols, mask=mask, other=1.0)
    diff = a - b
    result = tl.prod(diff, axis=0)
    tl.store(out + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        out = torch.empty(x1.shape[0], device=x1.device, dtype=x1.dtype)
        N = x1.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _prod_kernel[(x1.shape[0],)](x1, x2, out, N, BLOCK_N=BLOCK_N)
        return out
