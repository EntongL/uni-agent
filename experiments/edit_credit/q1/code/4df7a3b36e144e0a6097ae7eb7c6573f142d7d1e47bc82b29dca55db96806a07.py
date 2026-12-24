import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Compute digamma for each element, then an inclusive prefix sum.
    # tl.cumsum is unavailable for f64 on this backend, so do a manual scan.
    # N is small; iterate element by element building a running total.
    total = tl.zeros([1], dtype=tl.float64)
    for i in range(0, N):
        x = tl.load(X + i).to(tl.float64)
        # digamma psi(x): shift up by K, asymptotic, walk back down
        y = x
        for k in tl.static_range(8):
            y = y + 1.0
        psi_y = tl.log(y) - 1.0 / (2.0 * y) - 1.0 / (12.0 * y * y) + 1.0 / (120.0 * y * y * y * y)
        psi = psi_y
        for k in tl.static_range(8):
            psi = psi - 1.0 / (x + k)
        total = total + psi
        tl.store(Out + i, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=16)
        return out
