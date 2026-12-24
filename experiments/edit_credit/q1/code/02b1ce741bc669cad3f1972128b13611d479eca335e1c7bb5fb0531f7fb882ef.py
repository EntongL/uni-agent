import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        N, C, H, W,
                        SH, SW,
                        KH, KW,
                        BLOCK_HW: tl.constexpr):
    pid_hw = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)

    hw = pid_hw
    oh = hw // W
    ow = hw % W

    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            # rolled coordinates (circular)
            ih = (oh + SH - kh) % H
            iw = (ow + SW - kw) % W
            idx = ((pid_n * C + pid_c) * H + ih) * W + iw
            val = tl.load(X + idx)
            out_idx = ((pid_n * C + pid_c) * (KH * KW) + (kh * KW + kw)) * (H * W) + hw
            tl.store(Out + out_idx, val)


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
        N, C, H, W = x.shape
        SH = self.shift_amount
        SW = self.shift_amount
        KH, KW = self.kernel_size
        x = x.contiguous()
        out = torch.empty((N, C * KH * KW, H * W), device=x.device, dtype=x.dtype)
        BLOCK_HW = 8
        grid = (H * W, N, C)
        _roll_unfold_kernel[grid](x, out, N, C, H, W, SH, SW, KH, KW, BLOCK_HW=BLOCK_HW)
        return out
