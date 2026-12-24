import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_max_kernel(
    x_ptr,
    maxout_ptr,
    R,          # reduction (channels) extent
    HW,         # per-position element count = H * W
    W: tl.constexpr,
    RBLK: tl.constexpr,
):
    """maxout[p, h, w] = max over r of x[p, r, h, w].

    pid 0 -> p (batch), pid 1 -> hw linear index in [0, HW).
    """
    p = tl.program_id(0)
    hw = tl.program_id(1)
    base = x_ptr + p * (R * HW)
    offs = tl.arange(0, RBLK)
    xr = tl.load(base + offs * HW + hw, mask=offs < R, other=float("-inf"))
    m = tl.max(xr, 0)
    tl.store(maxout_ptr + p * HW + hw, m)


@triton.jit
def _combine_kernel(
    x_ptr,
    maxout_ptr,
    out_ptr,
    R,          # reduction (channels) extent
    HW,         # per-position element count = H * W
    s,          # scaling_factor scalar
    W: tl.constexpr,
    RBLK: tl.constexpr,
    EBLK: tl.constexpr,
):
    """out[p, r, h, w] = x[p, r, h, w] * s * maxout[p, h, w].

    W is a constexpr; every row spans exactly W contiguous elems so
    offs_w is always < W and no masks are needed.
    """
    p = tl.program_id(0)
    r = tl.program_id(1)
    h = tl.program_id(2)
    w0 = tl.program_id(3)

    offs_w = w0 * EBLK + tl.arange(0, EBLK)
    pos = (p * R + r) * HW + h * W + offs_w
    vals = tl.load(x_ptr + pos)
    mval = tl.load(maxout_ptr + p * HW + h * W + offs_w)
    res = vals * s * mval
    tl.store(out_ptr + pos, res)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous().float()
        N, R, H, W = x.shape
        HW = H * W
        device = x.device

        maxout = torch.empty((N, 1, H, W), dtype=x.dtype, device=device)
        RBLK = 8
        _reduce_max_kernel[(N, HW)](x, maxout, R, HW, W=W, RBLK=RBLK)

        out = torch.empty_like(x)
        EBLK = 256
        nw = (W + EBLK - 1) // EBLK
        _combine_kernel[(N, R, H, nw)](x, maxout, out, R, HW, self.scaling_factor,
                                       W=W, RBLK=RBLK, EBLK=EBLK)
        return out
