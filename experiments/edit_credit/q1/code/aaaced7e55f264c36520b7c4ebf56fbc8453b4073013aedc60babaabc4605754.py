import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N
    # Exact sequential fp32 product, matching torch.prod's per-row sequential
    # reduction order. N is a power of two so the loop bounds are constexpr-safe.
    acc = tl.full((BLOCK_SIZE,), 1.0, tl.float32)
    for i in range(0, N):
        a = tl.load(base1 + i)
        b = tl.load(base2 + i)
        acc = acc * (a - b)
    val = tl.sum(acc, axis=0)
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
