import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_diff_kernel(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N

    acc = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        a = tl.load(base1 + offs, mask=mask, other=0.0)
        b = tl.load(base2 + offs, mask=mask, other=0.0)
        diff = a - b
        acc *= tl.where(mask, diff, 1.0)

    # collapse product over the vector axis
    result = tl.sum(acc, axis=0)  # acc holds per-lane product; need full product
    tl.store(out_ptr + row, result)


@triton.jit
def _prod_diff_kernel2(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    a = tl.load(base1 + offs, mask=mask, other=0.0)
    b = tl.load(base2 + offs, mask=mask, other=0.0)
    diff = a - b
    prod = tl.prod(tl.where(mask, diff, 1.0), axis=0)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _prod_diff_kernel2[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
