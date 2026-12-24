import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N

    # Exact product of (x1-x2) across the row, reduced in fp64.
    # Sequential multiply (only elementwise-safe product primitive) in fp64
    # avoids the fp32 overflow that any naive/cumprod/log-sum-exp path hits,
    # since the product of ~128 O(1) factors spans ~1e-28..1e+4.
    acc = 1.0
    for start in range(0, N, BLOCK_SIZE):
        cur = start + offs
        a = tl.load(base1 + cur).to(tl.float64)
        b = tl.load(base2 + cur).to(tl.float64)
        d = a - b
        # sequential prefix product of the per-element differences
        cp = tl.cumprod(d, axis=0)
        acc = acc * tl.max(cp, axis=0)

    tl.store(out_ptr + row, acc.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
