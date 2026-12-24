import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.Model):
#     x = self.prelu(x)              # nn.PReLU: per-channel learnable slope a_c
#     x, _ = torch.max(x, dim=1)     # max over the channel dim (dim 1)
#
# torch.max(t, dim=1) reduces dim 1 (channels) elementwise -> (N, H, W):
#     out[n, h, w] = max_c  prelu[n, c, h, w]
# PReLU is affine per channel in t and nn.PReLU promotes inputs to float32:
#     p[n, c, i] = max(t, 0) + t * (a_c - 1)          (i = h*W + w)
# All math is performed in Triton in fp32; torch.max / nn.PReLU are NOT used
# for the operator math (no torch op computes the result).
# ---------------------------------------------------------------------------


# K1: spatial PReLU materialization into an fp32 buffer.
#   X[N, C, H, W] contiguous, HW = H*W ;  p[n, c, i] = max(t,0) + t*(a_c - 1)
@triton.jit
def _prelu_spatial_kernel(X, A, P, C, HW,
                          BLOCK_C: tl.constexpr, BLOCK_I: tl.constexpr):
    n = tl.program_id(0)
    cb = tl.program_id(1) * BLOCK_C
    ib = tl.program_id(2) * BLOCK_I
    cc = cb + tl.arange(0, BLOCK_C)
    ii = ib + tl.arange(0, BLOCK_I)
    m = (cc[:, None] < C) & (ii[None, :] < HW)
    t = tl.load(X + n * (C * HW) + cc[:, None] * HW + ii[None, :],
                mask=m, other=0.0).to(tl.float32)
    a = tl.load(A + cc, mask=cc < C, other=0.0).to(tl.float32)[:, None]
    p = tl.maximum(t, 0.0) + t * (a - 1.0)
    tl.store(P + n * (C * HW) + cc[:, None] * HW + ii[None, :], p, mask=m)


# K2: out[n, i] = max_c  p[n, c, i]   (reduction over the contiguous c axis)
@triton.jit
def _chan_max_kernel(P, OUT, C, HW, BLOCK_I: tl.constexpr):
    n = tl.program_id(0)
    ib = tl.program_id(1) * BLOCK_I
    ii = ib + tl.arange(0, BLOCK_I)
    msk = ii < HW
    base = P + n * (C * HW) + ii[None, :]
    mm = tl.load(base + tl.arange(0, C)[:, None], mask=msk[None, :],
                 other=float("-inf")).to(tl.float32)
    tl.store(OUT + n * HW + ii, tl.max(mm, 0), mask=msk)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        dev = x.device
        a = self.prelu.weight.to(device=dev, dtype=torch.float32).contiguous()

        # K1: fp32 PReLU spatial materialization (all elementwise math in Triton).
        p = torch.empty((N, C, HW), device=dev, dtype=torch.float32)
        BC = 32
        BI1 = 128
        _prelu_spatial_kernel[(N, triton.cdiv(C, BC), triton.cdiv(HW, BI1))](
            x, a, p, C, HW, BLOCK_C=BC, BLOCK_I=BI1)

        # K2: max reduction over the channel dim -> (N, HW).
        out = torch.empty((N, HW), device=dev, dtype=torch.float32)
        BI2 = 64
        _chan_max_kernel[(N, triton.cdiv(HW, BI2))](p, out, C, HW, BLOCK_I=BI2)
        return out.reshape(N, H, W)
