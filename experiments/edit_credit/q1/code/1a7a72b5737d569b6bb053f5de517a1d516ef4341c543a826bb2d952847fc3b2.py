import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out, S, L2, BLOCK_SIZE: tl.constexpr):
    # Per-row fused kernel: Mish activation then avg_pool1d(kernel=2, stride=2).
    # Reads input X (never mutated), writes fresh output Out.
    # out[r, j] = 0.5 * (mish(x[r, 2j]) + mish(x[r, 2j+1]))
    # X is contiguous with row stride S (== L == 2*L2). No inner loop: the whole
    # half-row tile of size L2 fits in BLOCK_SIZE.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    p0 = 2 * offs
    p1 = p0 + 1
    x0 = tl.load(X + row * S + p0)
    x1 = tl.load(X + row * S + p1)
    m0 = x0 * (1.0 / (1.0 + tl.exp(-x0)))
    m1 = x1 * (1.0 / (1.0 + tl.exp(-x1)))
    y = (m0 + m1) * 0.5
    tl.store(Out + row * L2 + offs, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, L = x.shape
        L2 = L // 2
        out = torch.empty((B, L2), device=x.device, dtype=x.dtype)
        _mish_avgpool1d_kernel[(B,)](x, out, L, L2, BLOCK_SIZE=L2)
        return out
