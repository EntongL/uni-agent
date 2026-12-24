import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N
    # Exact sequential fp32 product in torch's left-to-right per-row order.
    # N is a power of two so the loop bounds are constexpr-safe.
    acc = tl.full((BLOCK_SIZE,), 1.0, tl.float32)
    zero = tl.zeros((BLOCK_SIZE,), tl.int1)
    for i in range(0, N):
        a = tl.load(base1 + i)
        b = tl.load(base2 + i)
        d = (a - b).to(tl.float32)
        acc = acc * d
        # fp64 factor test: True iff d == 0.0 (not fooled by 0.0*inf -> nan).
        zero = zero | ((d.to(tl.float64) * 2.0) == 0.0)
    val = tl.sum(acc, axis=0)
    # torch.prod returns 0.0 when any factor is exactly 0.0.
    val = tl.where(zero, 0.0, val)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
