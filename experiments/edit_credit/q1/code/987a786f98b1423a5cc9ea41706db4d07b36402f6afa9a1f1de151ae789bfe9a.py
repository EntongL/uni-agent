import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         HW,
                         W,
                         TILE,
                         TILEC: tl.constexpr,
                         ):
    """Softmax along the C (dim=1) axis after elementwise tanh.

    X has shape [N, C, H, W] with C the innermost (reduction) axis.  The C
    values for one spatial position (n, h, w) are contiguous: offset
    n*(C*HW) + h*W + w + c.  A fixed grid of 256 programs is launched; each
    loops over its contiguous block of spatial positions (exactly TILE each).
    """
    pid = tl.program_id(0)
    i = tl.arange(0, TILE)
    r = pid * TILE + i

    n = r // HW
    hw = r - n * HW
    h = hw // W
    w = hw - h * W
    row_base = n * HW * 3 + hw

    c0 = tl.arange(0, TILEC)
    c_mask = c0 < 3

    x = tl.load(X + row_base[:, None] + c0[None, :], mask=c_mask[None, :], other=float('-inf'))
    t = tl.math.tanh(x)
    m = tl.max(t, 1)
    e = tl.exp(t - m[:, None])
    e = tl.where(c_mask[None, :], e, 0.0)
    s = tl.sum(e, 1)
    out = e / s[:, None]
    tl.store(Out + row_base[:, None] + c0[None, :], out, mask=c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        HW = H * W
        HW_TOTAL = N * HW

        NUM_PROGS = 256
        rows_per_prog = (HW_TOTAL + NUM_PROGS - 1) // NUM_PROGS
        TILE = max(triton.next_power_of_2(int(rows_per_prog)), 1)

        _tanh_softmax_kernel[(NUM_PROGS,)](
            x, out, HW, W, TILE,
            TILEC=4,
        )
        return out
