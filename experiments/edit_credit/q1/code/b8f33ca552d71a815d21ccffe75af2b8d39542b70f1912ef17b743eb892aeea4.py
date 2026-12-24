import torch
import torch.nn as nn
import triton
import triton.language as tl


# One program per (batch, channel) row.  The row lives along dim=1 (the
# contiguous last axis of a contiguous 4D tensor), so a single program can
# load the whole row, run an inclusive prefix sum with tl.cumsum, apply
# LeakyReLU, and store the result.  No cross-program dependence.
@triton.jit
def _cumsum_leakyrelu_kernel(
    x_ptr,
    out_ptr,
    C,
    H,
    W,
    slope,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h = rem % H

    base = ((b * C + c) * H + h) * W
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, 0)
    y = tl.where(cs >= 0.0, cs, slope * cs)
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.input_channels = input_channels
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B * C * H,)
        _cumsum_leakyrelu_kernel[grid](
            x, out, C, H, W, self.leaky_relu_slope,
            BLOCK_W=BLOCK_W,
        )
        return out
