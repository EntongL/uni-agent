import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x, out, N):
    # All computation in float32 to avoid f64 hardware limitations
    acc = tl.zeros([], dtype=tl.float32)
    for i in range(0, N):
        xv = tl.load(x + i).to(tl.float32)
        # Digamma via Euler-Maclaurin: psi(x) ~ log(x) - 1/(2x) - sum B_{2k}/(2k * x^{2k})
        lx = tl.log(xv)
        d = lx - 0.5 / xv
        x2 = xv * xv
        denom = x2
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
        buf = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.shape[0]
        _digamma_cumsum_kernel[(1,)](x, buf, N)
        return buf.to(torch.float64)
