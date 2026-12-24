import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x, out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x_vals = tl.load(x + offs, mask=mask, other=1.0)
    # Euler-Maclaurin series for digamma
    result = tl.log(x_vals) - 0.5 / x_vals
    x2 = x_vals * x_vals
    coeff = 0.5
    denom = x2
    for i in range(1, 10):
        coeff = coeff * (2 * i - 1) / (2 * i)
        denom = denom * x2
        result = result - coeff / denom
    # Manual cumulative sum: for each position j, sum result[0..j]
    # Use a loop where at step i we add result[i] to all positions >= i
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for i in range(0, BLOCK):
        val = tl.sum(tl.where(offs == i, result, 0.0))
        acc += tl.where(offs >= i, val, 0.0)
    tl.store(out + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        BLOCK = max(16, triton.next_power_of_2(N))
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
