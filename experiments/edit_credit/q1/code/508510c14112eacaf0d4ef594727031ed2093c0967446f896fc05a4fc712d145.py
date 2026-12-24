import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         HW,
                         W,
                         HW_TOTAL,
                         C,
                         C_TOTAL,
                         TILE,
                         BLOCK_C,
                         ):
    """Softmax along the C (dim=1) axis after elementwise tanh.

    X has shape [N, C, H, W] with C the innermost (reduction) axis.  The C
    values for one spatial position (n, h, w) are contiguous: offset
    n*C_TOTAL + h*W + w + c.  A fixed grid of 256 programs is launched; each
    loops over its spatial positions in tiles of TILE rows.  Per-row the C
    values are gathered into a vector and masked so out-of-range c contribute
    neither to the max nor to the denominator.  Keeping TILE small (512) and
    BLOCK_C small (4) limits per-program registers so the compiler stays within
    the on-chip UB budget.
    """
    pid = tl.program_id(0)
    r0 = pid * TILE

    c0 = tl.arange(0, BLOCK_C)
    c_mask = c0 < C

    r = r0 + tl.arange(0, TILE)
    r_mask = r < HW_TOTAL

    n = r // HW
    hw = r - n * HW
    h = hw // W
    w = hw - h * W
    row_base = n * C_TOTAL + hw

    x = tl.load(X + row_base[:, None] + c0[None, :],
                mask=r_mask[:, None] & c_mask[None, :], other=float('-inf'))
    t = tl.math.tanh(x)
    m = tl.max(t, 1)
    e = tl.exp(t - m[:, None])
    e = tl.where(c_mask[None, :], e, 0.0)
    s = tl.sum(e, 1)
    out = e / s[:, None]
    tl.store(Out + row_base[:, None] + c0[None, :], out,
             mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        HW = H * W
        HW_TOTAL = N * HW
        C_TOTAL = C * HW

        TILE = 512
        NUM_PROG = 256
        if HW_TOTAL > NUM_PROG * TILE:
            NUM_PROG = (HW_TOTAL + TILE - 1) // TILE

        _tanh_softmax_kernel[(NUM_PROG,)](
            x, out, HW, W, HW_TOTAL, C, C_TOTAL,
            TILE, 4,
        )
        return out
