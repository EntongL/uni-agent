import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(
    X, OUT,
    H, W,
    shift,
    HW: tl.constexpr,
    N_ITER: tl.constexpr,
    BLK: tl.constexpr,
):
    # OUT[b, c, h, w] = X[b, c, (h - shift) % H, (w - shift) % W]
    # (equivalent to torch.roll(X, shift, dims=(2, 3))).
    # OUT is a 1-D buffer of length B*C*HW; this program fills one channel plane.
    # Static loop count so the CANN backend lowers the loop cleanly.
    pid = tl.program_id(0)
    num = tl.constexpr(256)

    t0 = pid * BLK
    for _ in range(N_ITER):
        offs = t0 + tl.arange(0, BLK)
        mask = offs < HW

        h = offs // W
        w = offs % W
        sh = (h - shift) % H
        sw = (w - shift) % W

        xval = tl.load(X + (sh * W) + sw, mask=mask)
        tl.store(OUT + (h * W) + w, xval, mask=mask)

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
        shift = self.shift_amount
        HW = H * W

        out = torch.empty(B * C * HW, device=x.device, dtype=x.dtype)

        BLK = 1024
        N_ITER = (HW + 256 * BLK - 1) // (256 * BLK)
        grid = (256,)
        for b in range(B):
            xb = x[b]
            ob = out[b * C * HW:]
            for c in range(C):
                _roll_kernel[grid](
                    xb[c], ob[c * HW:],
                    H, W,
                    shift,
                    HW=HW,
                    N_ITER=N_ITER,
                    BLK=BLK,
                )
        return out
