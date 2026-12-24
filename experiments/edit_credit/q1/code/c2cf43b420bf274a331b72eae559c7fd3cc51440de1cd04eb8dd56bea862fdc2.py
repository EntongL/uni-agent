import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=8.0)
    # digamma via recurrence shift-up to >= 8, then asymptotic expansion.
    val = x
    corr = tl.zeros_like(val)
    for _ in tl.range(0, 16):
        low = val < 8.0
        corr = corr + tl.where(low, 1.0 / val, 0.0)
        val = tl.where(low, val + 1.0, val)
    inv = 1.0 / val
    inv2 = inv * inv
    dig = (tl.log(val) - 0.5 * inv
           - inv2 * (1.0 / 12.0
                     - inv2 * (1.0 / 120.0
                               - inv2 * (1.0 / 252.0
                                         - inv2 * (1.0 / 240.0
                                                   - inv2 * (5.0 / 660.0))))))
    dig = dig - corr
    # Manual inclusive prefix sum (tl.cumsum unsupported for f64 here).
    # dig is a 1-D block; compute running sum by iterating positions.
    acc = tl.zeros_like(dig)
    for i in tl.range(0, BLOCK):
        # contribution of element i to all positions >= i
        acc += tl.where(offs >= i, tl.sum(tl.where(offs == i, dig, 0.0)), 0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
