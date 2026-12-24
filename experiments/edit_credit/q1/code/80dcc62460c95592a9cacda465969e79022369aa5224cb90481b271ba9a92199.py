import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_diff_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x1_ptr + row * N + offs, mask=mask, other=1.0)
    b = tl.load(x2_ptr + row * N + offs, mask=mask, other=0.0)
    d = a - b
    d = tl.where(mask, d, 1.0)

    is_zero = d == 0.0
    is_neg = d < 0.0
    neg_count = tl.sum(is_neg.to(tl.int32), axis=0)
    sign = tl.where((neg_count % 2) == 0, 1.0, -1.0)

    absd = tl.abs(d)
    safe = tl.where(absd > 0.0, absd, 1.0)
    logsum = tl.sum(tl.log(safe), axis=0)
    mag = tl.exp(logsum)
    val = sign * mag
    val = tl.where(tl.sum(is_zero.to(tl.int32), axis=0) > 0, 0.0, val)
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_diff_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
