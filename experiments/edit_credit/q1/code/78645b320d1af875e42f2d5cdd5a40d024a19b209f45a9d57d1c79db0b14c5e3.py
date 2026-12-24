import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, OUT,
                          N: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(X + base + offs, mask=mask, other=0.0)
    is_nan = tl.math.isnan(x)
    nonnan = tl.where(is_nan, 0, 1)
    cnt = tl.sum(nonnan, axis=0)

    val = tl.where(is_nan, 0.0, 1.0 / cnt)
    tl.store(OUT + base + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.in_features
        out = torch.empty_like(x, dtype=torch.float32)

        BLOCK_N = triton.next_power_of_2(max(1, N))
        _isnan_softmax_kernel[(B,)](x, out, N=N, BLOCK_N=BLOCK_N)
        return out
