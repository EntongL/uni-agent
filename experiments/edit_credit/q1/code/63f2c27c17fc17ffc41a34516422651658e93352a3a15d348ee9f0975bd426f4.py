import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x, out, N, BLOCK: tl.constexpr):
    # Compute digamma + cumsum using scalar operations to avoid f64 reduction issues
    acc = tl.zeros([], dtype=tl.float64)
    for i in range(0, N):
        xv = tl.load(x + i)
        # Euler-Maclaurin series for digamma
        d = tl.log(xv) - 0.5 / xv
        x2 = xv * xv
        coeff = tl.full([], 0.5, dtype=tl.float64)
        denom = x2
        for j in range(1, 10):
            coeff = coeff * (2 * j - 1) / (2 * j)
            denom = denom * x2
            d = d - coeff / denom
        acc += d
        tl.store(out + i, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        _digamma_cumsum_kernel[(1,)](x, out, N)
        return out
