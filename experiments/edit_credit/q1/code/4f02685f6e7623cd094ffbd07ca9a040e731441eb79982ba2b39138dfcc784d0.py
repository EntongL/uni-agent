import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    X, OUT,
    H, W,
    shift,
    HW: tl.constexpr,
    N_ITER: tl.constexpr,
    BLK: tl.constexpr,
):
    # Static loop count so the CANN backend lowers the loop cleanly.
    # Each program handles 256 consecutive rows of the 2D [HW, 9] unfold tile.
    pid = tl.program_id(0)
    num = tl.constexpr(256)

    t0 = pid * BLK
    for _ in range(N_ITER):
        offs = t0 + tl.arange(0, BLK)
        mask = offs < HW

        hw = offs // 9
        t = offs % 9
        c = t // 3
        r = t % 3
        i = r // 3
        j = r % 3

        sh = (hw // W + i - shift) % H
        sw = (hw % W + j - shift) % W

        xoff = (c * (H * W)) + (sh * W) + sw
        xval = tl.load(X + xoff, mask=mask)

        ooff = (hw * HW) + (t * HW)
        tl.store(OUT + ooff, xval, mask=mask)

        t0 += num * BLK


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.kernel_size
        HW = H * W
        shift = self.shift_amount

        out = torch.empty((B, KH * KW * C, HW), device=x.device, dtype=x.dtype)

        BLK = 1024
        N_ITER = (HW + 256 * BLK - 1) // (256 * BLK)
        grid = (256,)
        for b in range(B):
            _roll_unfold_kernel[grid](
                x[b], out[b],
                H, W,
                shift,
                HW=HW,
                N_ITER=N_ITER,
                BLK=BLK,
            )
        return out
