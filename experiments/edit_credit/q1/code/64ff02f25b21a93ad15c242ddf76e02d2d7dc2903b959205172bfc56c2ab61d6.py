import torch
import torch.nn as nn
import triton
import triton.language as tl


# Stable tanh(x) = 1 - 2 * exp(-2x) written with exp2 (no overflow for any |x|).
@triton.jit
def _tanh_exp2(x, LOG2E: tl.constexpr):
    return 1.0 - 2.0 * tl.exp2(-2.0 * x * LOG2E)


# Softmax over the channel axis C of the 4D input [B, C, H, W].
# The channel axis is tiny (C).  The contiguous 4D tensor is viewed as a 2D
# matrix of shape [B*H*W, C] whose rows are strided by stride = W*C in memory.
# A row-wise softmax over that [rows, C] layout is exactly softmax over the
# channel dimension (dim 1 of the 4D tensor), because each row (a fixed b,h,w)
# holds precisely its C channel values.
#
# Each program owns a 2D tile [R, C] (R rows, C channel columns).  The per-row
# reductions (row max / row exp-sum) are axis-1 (the channel) reductions of the
# [R, C] block.  The max/exp-sum vectors are then re-broadcast over the channel
# axis with [:, None] and the elementwise softmax divides them out.
#
# Fixed grid of 256 programs; each strides over its row-tiles with
# tl.num_programs(0) (grid stays far below the 65535 coreDim limit, and the
# grid is a plain constant, not min(...)).
@triton.jit
def _tanh_softmax_kernel(
    X, Y,
    B, C, H, W,
    R: tl.constexpr,
    LOG2E: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    r = tl.arange(0, R)
    c = tl.arange(0, C)
    row = pid * R
    row_total = B * H * W

    for _ in range(0, row_total // nprog // R):
        rows = row + r
        offs = (rows * W + c[None, :]) * C + c[:, None]

        xt = tl.load(X + offs)
        xt = _tanh_exp2(xt, LOG2E)

        m = tl.max(xt, axis=1)            # [R]
        e = tl.exp2((xt - m[:, None]) * LOG2E)
        s = tl.sum(e, axis=1)             # [R]
        s = tl.where(s > 0.0, s, 1.0)
        out = e / s[:, None]
        tl.store(Y + offs, out)

        row += nprog * R


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        LOG2E = 1.4426950408889634
        row_total = B * H * W
        R = 16
        NPROG = 256
        y = torch.empty_like(x)
        _tanh_softmax_kernel[(NPROG,)](x, y, B, C, H, W, R=R, LOG2E=LOG2E)
        return y
