import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out, S, L2, BLOCK_SIZE: tl.constexpr):
    # Per-row fused kernel: Mish activation then avg_pool1d(kernel=2, stride=2).
    # Reads input X (never mutated), writes fresh output Out.
    # out[r, j] = 0.5 * (mish(x[r, 2j]) + mish(x[r, 2j+1]))
    row = tl.program_id(0)
    base = X + row * S
    o = Out + row * L2
    offs = tl.arange(0, BLOCK_SIZE)
    for off in range(0, L2, BLOCK_SIZE):
        p0 = 2 * off + offs
        p1 = p0 + 1
        x0 = tl.load(base + p0)
        x1 = tl.load(base + p1)
        s0 = 1.0 / (1.0 + tl.exp(-x0))
        s1 = 1.0 / (1.0 + tl.exp(-x1))
        m0 = x0 * s0
        m1 = x1 * s1
        y = (m0 + m1) * 0.5
        tl.store(o + offs, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, L = x.shape
        L2 = L // 2
        x = x.contiguous()
        out = torch.empty((B, L2), device=x.device, dtype=x.dtype)
        _mish_avgpool1d_kernel[(B,)](x, out, L, L2, BLOCK_SIZE=128)
        return out
