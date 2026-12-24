import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    Xp,
    Op,
    C,
    H,
    W,
    kH,
    kW,
    shift,
    Lw,
    TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pos = tl.program_id(1)
    i = pos // Lw
    j = pos % Lw

    # circular (rolled) column of the patch top-left corner; row is in-bounds
    w0 = (j - shift) % W
    h0 = i - shift

    # F.unfold channel order: c * (kH * kW) + r * kW + cc
    offs = tl.arange(0, TILE)
    mask = offs < C * kH * kW
    c = offs // (kH * kW)
    r = (offs % (kH * kW)) // kW
    cc = offs % kW

    h = h0 + r
    w = w0 + cc

    xval = tl.load(Xp + pid_b * C * H * W + c * H * W + h * W + w, mask=mask)
    tl.store(Op + pid_b * C * kH * kW * pos + offs, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kH = kernel_size[0]
        self.kW = kernel_size[1]
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        kH, kW = self.kH, self.kW
        Lh = H - kH + 1
        Lw = W - kW + 1
        out = torch.empty((B, C * kH * kW, Lh * Lw), dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out
        tile = triton.next_power_of_2(C * kH * kW)
        grid = (B, Lh * Lw)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, kH, kW, self.shift_amount, Lw, tile
        )
        return out
