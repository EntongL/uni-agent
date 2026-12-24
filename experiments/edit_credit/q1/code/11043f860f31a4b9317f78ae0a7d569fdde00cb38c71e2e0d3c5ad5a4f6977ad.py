import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(x1_ptr + row * BLOCK_SIZE + offs)
    b = tl.load(x2_ptr + row * BLOCK_SIZE + offs)
    d = a - b
    # fp32 sequential prefix product of the per-element differences; the final
    # prefix value is the row product (exact up to fp32 associativity).
    cp = tl.cumprod(d, axis=0)
    val = tl.max(cp, axis=0)
    tl.store(out_ptr + row, val.to(tl.float64))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, dtype=torch.float64, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
