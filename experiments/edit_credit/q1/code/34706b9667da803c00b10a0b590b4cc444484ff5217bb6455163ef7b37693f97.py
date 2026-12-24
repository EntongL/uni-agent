import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    X, OUT,
    C, H, W,
    SB, SC, SH, SW,
    BLOCK_SIZE: tl.constexpr,
):
    # Softmax over the C (dim1) axis.  One program per (b*h, w) column; the
    # C values are contiguous at base + c*SC (SC == 1).  Grid is 2D (B*H, W)
    # so the per-element column count stays a single small block.
    r = tl.program_id(0)
    w = tl.program_id(1)
    b = r // H
    h = r % H
    base = b * SB + h * SH + w * SW

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    x = tl.load(X + base + offs * SC, mask=mask, other=float("-inf"))

    # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2 = tl.exp(2.0 * x)
    tanh_x = (e2 - 1.0) / (e2 + 1.0)

    mx = tl.max(tanh_x, 0)
    e = tl.exp(tanh_x - mx)
    denom = tl.sum(e, 0)
    out = e / denom

    tl.store(OUT + base + offs * SC, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        sh = x.shape
        S = x.stride()
        B, C, H, W = sh
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(B * H, W)](
            x, out,
            C, H, W,
            S[0], S[1], S[2], S[3],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
