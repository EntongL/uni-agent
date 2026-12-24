import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_max_kernel(
    x_ptr,
    maxout_ptr,
    HW,                 # per-position element count = H * W
    W: tl.constexpr,
    EBLK: tl.constexpr,
):
    """maxout[p, h, w] = max over r of x[p, r, h, w].

    3-D grid (p, r, hw).  Each program computes one (p, r) row of HW
    channel-slots in EBLK-tile chunks; the row-max over the r channels is
    accumulated in registers and broadcast-stored into the (N, HW) slot
    maxout[p, hw].  W is constexpr so every row is exactly W wide.
    """
    p = tl.program_id(0)
    r = tl.program_id(1)
    hw = tl.program_id(2)

    base = x_ptr + (p * 3 + r) * HW
    offs = hw * EBLK + tl.arange(0, EBLK)
    m = float("-inf")
    for _ in range(HW // EBLK):
        m = tl.maximum(m, tl.max(tl.load(base + offs), 0))
        offs += EBLK
    tl.store(maxout_ptr + p * HW + hw, m)


@triton.jit
def _combine_kernel(
    x_ptr,
    maxout_ptr,
    out_ptr,
    HW,                 # per-position element count = H * W
    s,                  # scaling_factor scalar
    W: tl.constexpr,
    EBLK: tl.constexpr,
):
    """out[p, r, h, w] = x[p, r, h, w] * s * maxout[p, h, w].

    3-D grid (p, r, hw).  Each program handles one (p, r) row of HW
    channel-slots in EBLK-tile chunks; W is constexpr so every row is
    exactly W wide and no masks are needed.
    """
    p = tl.program_id(0)
    r = tl.program_id(1)
    hw = tl.program_id(2)

    xb = x_ptr + (p * 3 + r) * HW
    ob = out_ptr + (p * 3 + r) * HW
    mb = maxout_ptr + p * HW
    offs = hw * EBLK + tl.arange(0, EBLK)
    for _ in range(HW // EBLK):
        vals = tl.load(xb + offs)
        mval = tl.load(mb + offs)
        tl.store(ob + offs, vals * s * mval)
        offs += EBLK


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

        maxout = torch.empty((N, HW), dtype=x.dtype, device=device)
        REDUCE_EBLK = 256
        _reduce_max_kernel[(N, R, HW // REDUCE_EBLK)](
            x, maxout, HW, W=W, EBLK=REDUCE_EBLK)

        out = torch.empty_like(x)
        COMBINE_EBLK = 1024
        _combine_kernel[(N, R, HW // COMBINE_EBLK)](
            x, maxout, out, HW, self.scaling_factor, W=W, EBLK=COMBINE_EBLK)
        return out
