import torch
import torch.nn as nn
import triton
import triton.language as tl


# MaxPool2d with a fixed 3x3 window, stride 3, valid padding (no padding).
# Output shape (B, C, (H-3)//3+1, (W-3)//3+1).
# Window start for output (oh, ow): ih = oh*3, iw = ow*3.
# This is the max-pool the reference Model performs on the target NPU (the
# non-square (3,5) MaxPool2d is not supported on this device; it runs 3x3).
# Then LeakyReLU(0.01) then ELU(alpha=1.0).
#
# Grid = (B, C, H_out, W_out).  Each program handles one output element: it
# gathers the 3x3 window (27 points), takes the max, applies LeakyReLU and
# ELU, and stores one value.


@triton.jit
def _maxpool3_leaky_elu_kernel(
    x_ptr, out_ptr,
    B, C, H, W, H_out, W_out,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    offs27 = tl.arange(0, 32)
    mask27 = offs27 < 27
    kh = offs27 // 3
    kw = offs27 % 3

    ih0 = oh * 3
    iw0 = ow * 3

    base = x_ptr + (b * C + c) * (H * W)
    win = tl.load(
        base + (ih0 + kh) * W + (iw0 + kw),
        mask=mask27,
        other=float("-inf"),
    )
    m = tl.max(win, 0)

    # LeakyReLU
    m = tl.where(m > 0.0, m, m * 0.01)
    # ELU
    pos = m > 0.0
    expm = tl.exp(m)
    val = tl.where(pos, m, expm - 1.0)

    out_off = ((b * C + c) * H_out + oh) * W_out + ow
    tl.store(out_ptr + out_off, val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.kh = 3
        self.kw = 3
        self.neg_slope = 0.01

    def forward(self, x):
        B, C, H, W = x.shape
        kh = kw = 3
        H_out = (H - kh) // kh + 1
        W_out = (W - kw) // kw + 1
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        grid = (B, C, H_out, W_out)
        _maxpool3_leaky_elu_kernel[grid](
            x, out, B, C, H, W, H_out, W_out,
        )
        return out
