import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused roll + BatchNorm3d (training-mode batch statistics).
# grid[0]=B, grid[1]=H, grid[2]=W.  Each program owns one (b,h,w) spatial
# position; it gathers that channel-column (D x C contiguous in x), derives the
# per-channel batch statistics with an in-kernel tl.sum (each position spans the
# whole channel), applies the affine, and stores the rolled output.  Single
# Triton launch, no atomics, no cross-program reads.
@triton.jit
def _rollbn_kernel(
    x,
    y,
    weight,
    bias,
    B,
    C,
    H,
    W,
    D,
    s,
    eps,
    M,
    BLOCK_M: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    d = tl.arange(0, BLOCK_M)
    c = tl.arange(0, BLOCK_C)
    off = d[:, None] * C + c[None, :]

    src_base = (((b * C) * H + h) * W + w) * D * C
    xv = tl.load(x + src_base + off)          # [BLOCK_M, BLOCK_C] over (d,c)

    sumc = tl.sum(xv, 0)                      # per-channel sum over D
    sumsqc = tl.sum(xv * xv, 0)
    mn = sumc / M
    varc = sumsqc / M - mn * mn
    std = tl.sqrt(varc + eps)

    wgt = tl.load(weight + c)
    bst = tl.load(bias + c)
    out = (xv - mn[None, :]) / std[None, :] * wgt[None, :] + bst[None, :]

    # roll by +s on dims (0,1,2): dest (b+s, h+s, w+s, d, c) % size
    b2 = (b + s) % B
    h2 = (h + s) % H
    w2 = (w + s) % W
    dst_base = ((((b2 * C) * H + h2) * W + w2) * D) * C
    tl.store(y + dst_base + off, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        s = self.roll_amount % B
        eps = self.batchnorm.eps
        BN = self.batchnorm

        BM = 1
        while BM < D:
            BM *= 2
        BC = 1
        while BC < C:
            BC *= 2

        y = torch.empty_like(x)
        grid = (B, H, W)
        _rollbn_kernel[grid](
            x, y, BN.weight, BN.bias,
            B, C, H, W, D, s, eps, float(D),
            BLOCK_M=BM, BLOCK_C=BC,
        )
        return y
