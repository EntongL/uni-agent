import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(X1 + row * K + offs).to(tl.float32)
    b = tl.load(X2 + row * K + offs).to(tl.float32)
    d = a - b
    # product(d) == exp(sum(log|d|)) up to the sign.  fp32 math keeps |d| in
    # range; a tiny epsilon floor stops fp16 log-domain underflow and leaves
    # fp32 tiny values essentially unchanged (epsilon < fp16 min).
    ad = tl.abs(d) + 1e-30
    mag = tl.exp(tl.sum(tl.log(ad), axis=0))
    # sign via the most-negative element (sign-invariant under fp16<->fp32 cast).
    mn = tl.sum(tl.where(d < 0.0, d, 0.0), axis=0)
    val = tl.where(mn < 0.0, -mag, mag)
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _rowprod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
