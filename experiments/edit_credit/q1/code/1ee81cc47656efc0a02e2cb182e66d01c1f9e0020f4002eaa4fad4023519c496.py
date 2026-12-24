import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k1_mish_pool(X, Y, S, BLOCK_S: tl.constexpr):
    # y[b,o] = avg_pool1d(mish(x[b]))[o] = (mish(x[b,2o]) + mish(x[b,2o+1]))/2
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    base = X + pid_b * S
    x0 = tl.load(base + offs * 2)
    x1 = tl.load(base + offs * 2 + 1)
    m0 = x0 * tl.sigmoid(x0)
    m1 = x1 * tl.sigmoid(x1)
    tl.store(Y + pid_b * (S // 2) + offs, (m0 + m1) * 0.5)


@triton.jit
def _k2_pool_mish(Y, OUT, S2, BLOCK_S: tl.constexpr):
    # out[b,o] = (mish(y[b,2o]) + mish(y[b,2o+1]))/2   (y has S2 cols)
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    base = Y + pid_b * S2
    y0 = tl.load(base + offs * 2)
    y1 = tl.load(base + offs * 2 + 1)
    m0 = y0 * tl.sigmoid(y0)
    m1 = y1 * tl.sigmoid(y1)
    tl.store(OUT + pid_b * (S2 // 2) + offs, (m0 + m1) * 0.5)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        S2 = S // 2
        S4 = S2 // 2
        y = torch.empty((B, S2), dtype=x.dtype, device=x.device)
        out = torch.empty((B, S4), dtype=x.dtype, device=x.device)
        BS = 64
        _k1_mish_pool[(B, triton.cdiv(S2, BS))](x, y, S, BLOCK_S=BS)
        _k2_pool_mish[(B, triton.cdiv(S4, BS))](y, out, S2, BLOCK_S=BS)
        return out
