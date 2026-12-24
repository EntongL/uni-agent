import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x, out, N):
    # Compute digamma + cumsum using scalar operations
    # Use log2 instead of log since vln (natural log) doesn't support f64
    LOG2 = 1.442695040888963407359924681001892137426645954152984
    acc = tl.zeros([], dtype=tl.float64)
    for i in range(0, N):
        xv = tl.load(x + i)
        # Euler-Maclaurin series for digamma: psi(x) ~ log(x) - 1/(2x) - sum B_{2k}/(2k x^{2k})
        # log(x) = log2(x) * ln(2)
        lx = tl.log2(xv) * 0.6931471805599453094172321214581765680755
        d = lx - 0.5 / xv
        x2 = xv * xv
        denom = x2
        # B2/2 = 1/12, B4/4 = -1/120, B6/6 = 1/252, B8/8 = -1/240, B10/10 = 5/66
        d = d - (1.0 / 12.0) / denom
        denom = denom * x2
        d = d + (1.0 / 120.0) / denom
        denom = denom * x2
        d = d - (1.0 / 252.0) / denom
        denom = denom * x2
        d = d + (1.0 / 240.0) / denom
        denom = denom * x2
        d = d - (5.0 / 66.0) / denom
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
