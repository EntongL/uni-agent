import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# tanh(x) then softmax over dim=1 (the C axis) for a [B, C, H, W] tensor.
#
# Layout is NCHW, so the C axis is the contiguous axis and one C-row of
# length C is a contiguous memory block.  Softmax runs over that row only,
# so a single program per C-row is sufficient: it loads the whole row,
# applies tanh, normalises, and stores the row.  With C = 3 the per-program
# working set is tiny, so no tiling / multi-buffer ub pressure arises.
#
# Grid = B*H*W programs (1-D, < 65535 coreDim limit).  Program r owns
# C-row (r // (H*W)) * (H*W) + (r % (H*W)) and its address base is
# row * C (C is the contiguous stride).
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_softmax_kernel(X, OUT, HW, C: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // HW          # C-row index = b * HW + h * W + w
    HW_ = HW                 # alias for readability
    base = row * C

    c = tl.arange(0, C)
    x = tl.load(X + base + c)

    # tanh(x) via the exp identity  tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2 = tl.exp(2.0 * x)
    t = (e2 - 1.0) / (e2 + 1.0)

    # softmax over the C axis
    m = tl.max(t, 0)
    e = tl.exp(t - m)
    s = tl.sum(e, 0)
    p = e / s

    tl.store(OUT + base + c, p)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        HW = H * W
        grid = (B * HW,)
        _tanh_softmax_kernel[grid](x, out, HW, C=C)
        return out
