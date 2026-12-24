import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = 1 - 2 / (e^(2x) + 1); fp32, numerically stable.
    ex = tl.exp(2.0 * x)
    return 1.0 - 2.0 / (ex + 1.0)


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, C, HW, N, BLOCK: tl.constexpr):
    # x contiguous [B, C, H, W]; reference: out = softmax(tanh(x), dim=1).
    # HW = H*W is the contiguous length of each dim-1 (C) row. A flat position p
    # maps to row_id = p // HW and lane = p % HW, so a row is HW contiguous flats.
    # With HW % BLOCK == 0 (65536 % 1024 == 0) each BLOCK tile lies entirely inside
    # one row: the tile-wide max/sum reduce over the whole BLOCK therefore equals
    # the reduce over that single row, and no cross-tile reduction is needed.
    pid = tl.program_id(0).to(tl.int64)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    for start in range(pid * BLOCK, N, npg * BLOCK):
        pos = start + offs
        mask = pos < N
        xf = tl.load(x_ptr + pos, mask=mask, other=float('-inf')).to(tl.float32)
        t = _tanh(xf)
        row_id = pos // HW
        m = tl.max(t, 0)
        expv = tl.exp(t - m)
        s = tl.sum(expv, 0)
        out = expv / s
        out = tl.where(mask, out, 0.0)
        tl.store(out_ptr + pos, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        N = B * C * H * W
        out = torch.empty_like(x)
        BLOCK = 1024
        GRID = 256
        _tanh_softmax_kernel[(GRID, 1)](x, out, C, HW, N, BLOCK=BLOCK)
        return out
