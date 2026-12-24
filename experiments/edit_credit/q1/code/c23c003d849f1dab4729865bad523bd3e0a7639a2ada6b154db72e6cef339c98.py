import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_diag_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    v = tl.load(X + base + cols, mask=mask, other=0.0)
    b = (v != v).to(tl.float32)          # NaN detection -> 0/1
    b = tl.where(mask, b, 0.0)
    total = tl.sum(b)                    # count of NaNs in row
    r = tl.exp(b - total)                # diagnostic: exp only, no division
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
        _isnan_softmax_diag_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
