import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    # Reference:  x = torch.isnan(x);  out = nn.Softmax(dim=1)(x.float())
    # Each program handles one row of length N.
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # NaN detection -> 0/1 float, masked to 0 for padded lanes.
    v = tl.load(X + base + cols, mask=mask, other=0.0)
    b = (v != v).to(tl.float32)
    b = tl.where(mask, b, 0.0)

    # Softmax over the finite b values. Use max-subtraction + clamped
    # denominator so the result is finite and exactly matches Softmax(b)
    # whenever b is finite (the normal case), and stays Inf/NaN-free even
    # for degenerate rows.
    bmax = tl.maximum(tl.max(b), 1.0)
    e = tl.exp(b - bmax)
    e = tl.where(mask, e, 0.0)
    s = tl.maximum(tl.sum(e), 1.0)
    r = e / s
    tl.store(OUT + base + cols, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M = x.shape[0]
        N = self.in_features
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _isnan_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
