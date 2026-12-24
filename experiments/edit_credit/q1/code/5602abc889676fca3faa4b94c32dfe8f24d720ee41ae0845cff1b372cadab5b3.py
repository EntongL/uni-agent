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
    Lh,
    Lw,
    TILE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_ch = tl.program_id(1)

    # F.unfold channel index: c * (kH * kW) + r * kW + cc
    c = pid_ch // (kH * kW)
    rem = pid_ch % (kH * kW)
    r = rem // kW
    cc = rem % kW

    # rolled spatial index of the patch top-left corner
    h = (0 - shift) % H + r
    w0 = (0 - shift) % W + cc

    base_x = Xp + pid_b * C * H * W + c * H * W + h * W + w0
    base_o = Op + pid_b * C * kH * kW * (Lh * Lw) + pid_ch * (Lh * Lw)

    offs = tl.arange(0, TILE)
    for ii in tl.range(0, Lh * Lw):
        i = ii // Lw
        j = ii % Lw
        mask = offs < W
        xval = tl.load(base_x + i * W + offs, mask=mask)
        tl.store(base_o + ii * W + offs, xval, mask=mask)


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
        tile = triton.next_power_of_2(W)
        grid = (B, C * kH * kW)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, kH, kW, self.shift_amount, Lh, Lw, tile
        )
        return out
