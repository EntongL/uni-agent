import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diff_prod_kernel(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x1 = tl.load(x1_ptr + row * N + offs_n, mask=mask, other=0.0)
    x2 = tl.load(x2_ptr + row * N + offs_n, mask=mask, other=0.0)
    diff = x1 - x2
    prod = tl.prod(diff, axis=0)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _diff_prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
