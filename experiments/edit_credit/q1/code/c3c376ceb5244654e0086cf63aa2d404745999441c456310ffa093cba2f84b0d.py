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
    BLK: tl.constexpr,
):
    # One 2D tile per program iteration.  OUT[b, hw, t] = X[b, c, sh, sw]
    # where t = c*(KH*KW)+i*KW+j and sh/sw are the rolled (circular) coords.
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    total = 2 * 16 * HW
    t0 = pid * BLK
    while t0 < total:
        offs = t0 + tl.arange(0, BLK)
        mask = offs < total

        b = offs // (HW * 9)
        rem = offs % (HW * 9)
        hw = rem // 9
        t = rem % 9
        c = t // 3
        r = t % 3
        i = r // 3
        j = r % 3

        sh = (hw // W + i - shift) % H
        sw = (hw % W + j - shift) % W

        xoff = (b * (3 * H * W)) + (c * (H * W)) + (sh * W) + sw
        xval = tl.load(X + xoff, mask=mask)

        ooff = (b * (9 * HW * HW)) + (hw * HW) + (t * HW)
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
        grid = (256,)
        _roll_unfold_kernel[grid](
            x, out,
            H, W,
            shift,
            HW=HW,
            BLK=BLK,
        )
        return out
