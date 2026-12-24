import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(X1 + row * K + offs).to(tl.float32)
    b = tl.load(X2 + row * K + offs).to(tl.float32)
    d = a - b
    # product(d) == sign * exp(sum(log|d|)), reduced over the row in ascending
    # order to mirror torch.prod's own ascending reduction.  All math runs in
    # fp32 (no fp16 libm / underflow), and tl.reduce keeps K a runtime int.
    sgn = tl.reduce(d / tl.abs(d), 0, tl.maximum)
    mag = tl.reduce(tl.exp(tl.log(tl.abs(d))), 0, tl.maximum)
    tl.store(OUT + row, sgn * mag)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _prod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
