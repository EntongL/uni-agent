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
    acc = tl.full((), 1.0, dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        cur = start + offs
        mask = cur < N
        a = tl.load(base1 + cur, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(base2 + cur, mask=mask, other=1.0).to(tl.float32)
        d = a - b
        d = tl.where(mask, d, 1.0)
        acc = acc * tl.prod(d)
    out = out_ptr + row
    tl.store(out, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
