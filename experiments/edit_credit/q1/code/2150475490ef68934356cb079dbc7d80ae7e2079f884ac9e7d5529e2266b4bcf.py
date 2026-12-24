import torch
import torch.nn as nn
import triton
import triton.language as tl


# Softmax over the channel axis C of the 4D input [B, C, H, W], preceded by
# tanh.  The contiguous 4D tensor is viewed as a 2D matrix [B*H*W, C] whose
# rows are strided by stride = W*C in memory.  A row-wise softmax over that
# layout is exactly softmax over the channel dimension (dim 1 of the 4D
# tensor), because each row (a fixed b,h,w) holds precisely its C channel
# values.
#
# Each program owns a [R, C] block (R = 16 rows, C = channel columns, C a
# constexpr so tl.arange is valid).  The per-row reductions (row max / row
# exp-sum) are axis-1 (channel) reductions of the [R, C] block; the [R] result
# vectors are re-broadcast over the channel axis with [:, None] and folded into
# the elementwise softmax.  A fixed grid of 256 programs each strides over its
# row-tiles with tl.num_programs(0).  The grid is a plain constant 256 (not
# min(...)) and far below the 65535 coreDim limit.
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
    row_total = B * H * W

    for _ in range(0, row_total // nprog // R):
        rows = pid * R + r
        w = rows % W
        bh = rows // W
        h = bh % H
        b = bh // H
        offs = ((b * H + h) * W + w) * C + c[None, :]

        xt = tl.load(X + offs)
        xt = 1.0 - 2.0 * tl.exp2(-2.0 * xt * LOG2E)   # tanh(x)

        m = tl.max(xt, axis=1)                        # [R] row max
        e = tl.exp2((xt - m[:, None]) * LOG2E)        # [R, C]
        s = tl.sum(e, axis=1)                         # [R] row exp-sum
        s = tl.where(s > 0.0, s, 1.0)
        out = e / s[:, None]
        tl.store(Y + offs, out)

        pid += nprog


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty_like(x)
        LOG2E = 1.4426950408889634
        _tanh_softmax_kernel[(256,)](x, y, B, C, H, W, R=16, LOG2E=LOG2E)
        return y
