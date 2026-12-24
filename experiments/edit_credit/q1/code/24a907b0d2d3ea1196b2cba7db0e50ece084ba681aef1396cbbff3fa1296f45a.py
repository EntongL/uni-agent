import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(
    X, Y,
    B, W, W_OUT, PAD_L,
    pad_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    base_y = Y + pid_b * W_OUT
    x_row = X + pid_b * W

    for start in range(0, W_OUT, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < W_OUT

        in_left = cols < PAD_L
        in_mid = (cols >= PAD_L) & (cols < PAD_L + W)
        xcol = cols - PAD_L

        xv = tl.load(x_row + xcol, mask=mask & in_mid & (xcol < W), other=0.0)
        val = tl.where(in_left | (cols >= PAD_L + W), pad_value, xv)
        tl.store(base_y + cols, tl.cos(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding = nn.ConstantPad1d(padding_size, padding_value)
        self.pad_l = int(padding_size[0])
        self.pad_r = int(padding_size[1])
        self.pad_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, W = x.shape
        W_OUT = W + self.pad_l + self.pad_r
        y = torch.empty((B, W_OUT), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, 1)
        _pad1d_cos_kernel[grid](
            x, y, B, W, W_OUT, self.pad_l, self.pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
