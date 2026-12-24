import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    X, OUT,
    B, C, H, W, KH, KW,
    shift,
    HW: tl.constexpr,
    OUT_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = B * HW * OUT_COLS

    row = pid
    while row < total:
        b = row // (HW * OUT_COLS)
        rem = row % (HW * OUT_COLS)
        hw = rem // OUT_COLS
        col = rem % OUT_COLS

        out_base = X + b * C * H * W
        out_ptr = OUT + b * (C * KH * KW * HW) * HW + hw * OUT_COLS

        for t in range(OUT_COLS):
            c = t // (KH * KW)
            r = t % (KH * KW)
            i = r // KW
            j = r % KW
            src_h = (hw // W + i - shift) % H
            src_w = (hw % W + j - shift) % W
            val = tl.load(out_base + c * H * W + src_h * W + src_w)
            tl.store(out_ptr + t * HW, val)

        row += num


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
        OUT_COLS = C * KH * KW
        shift = self.shift_amount

        out = torch.empty((B, KH * KW * C, HW), device=x.device, dtype=x.dtype)

        grid = (256,)
        _roll_unfold_kernel[grid](
            x, out,
            B, C, H, W, KH, KW,
            shift,
            HW=HW,
            OUT_COLS=OUT_COLS,
        )
        return out
