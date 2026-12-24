import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N):
    # Sequential scalar loop: load each element, compute digamma, accumulate sum.
    # Only uses 0-d / scalar fp64 ops (log, div, add, mul) which the backend supports.
    acc = tl.zeros((), dtype=tl.float64)
    for idx in range(0, N):
        x = tl.load(X + idx)
        # digamma via asymptotic expansion (valid for x > 0)
        # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k) * x^{-(2k)}
        r = tl.log(x) - 0.5 / x
        x2 = x * x
        term = 1.0 / x2
        r = r + (1.0 / 6.0) * term
        term = term / x2
        r = r + (-1.0 / 30.0) * term
        term = term / x2
        r = r + (1.0 / 42.0) * term
        term = term / x2
        r = r + (-1.0 / 30.0) * term
        term = term / x2
        r = r + (5.0 / 66.0) * term
        term = term / x2
        r = r + (-691.0 / 2730.0) * term
        term = term / x2
        r = r + (7.0 / 6.0) * term
        term = term / x2
        r = r + (-3617.0 / 510.0) * term
        term = term / x2
        r = r + (43867.0 / 2470.0) * term
        term = term / x2
        r = r + (-174611.0 / 330.0) * term
        term = term / x2
        r = r + (854513.0 / 130.0) * term
        acc = acc + r
        tl.store(Out + idx, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        _digamma_cumsum_kernel[(1,)](x, out, n)
        return out
