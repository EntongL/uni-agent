import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x, out, N, BLOCK: tl.constexpr):
    # Euler-Maclaurin series for the digamma function
    result = tl.log(x) - 0.5 / x
    x2 = x * x
    coeff = 0.5
    denom = x2
    for i in range(1, 10):
        coeff = coeff * (2 * i - 1) / (2 * i)
        denom = denom * x2
        result = result - coeff / denom
    tl.store(out, result)


@triton.jit
def _digamma_cumsum_kernel(x, out, N, BLOCK: tl.constexpr):
    # Load and compute digamma
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x_vals = tl.load(x + offs, mask=mask, other=0.0)
    result = tl.log(x_vals) - 0.5 / x_vals
    x2 = x_vals * x_vals
    coeff = 0.5
    denom = x2
    for i in range(1, 10):
        coeff = coeff * (2 * i - 1) / (2 * i)
        denom = denom * x2
        result = result - coeff / denom
    # Cumulative sum
    cumsum = tl.cumsum(result)
    tl.store(out + offs, cumsum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        BLOCK = max(16, triton.next_power_of_2(N))
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
