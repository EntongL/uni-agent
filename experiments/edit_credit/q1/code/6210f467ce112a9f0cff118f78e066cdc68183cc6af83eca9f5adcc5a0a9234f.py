import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                            B, C, H, W,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # 1D grid: one program per (b, c, h) triple.
    # row h is fixed; iterate over all W columns in one row tile.
    idx = tl.program_id(0)
    b = idx // (C * H)
    rem = idx - b * (C * H)
    c = rem // H
    h = rem - c * H

    row0 = x_ptr + ((b * C + c) * H + h) * W  # start of element (b, c, h, 0)

    offs_w = tl.arange(0, BLOCK_W)
    wmask = offs_w < W

    # PReLU weight broadcasts over the whole (B,C,H,W) tensor (num_parameters == 1).
    w = tl.load(w_ptr)

    x_row = tl.load(row0 + offs_w, mask=wmask, other=0.0)
    x_row = tl.where(x_row > 0.0, x_row, w * x_row)

    # torch.tril on the last two dims: keep element when row(h) >= col(w).
    x_row = tl.where(offs_w <= h, x_row, 0.0)

    bias_val = tl.load(bias_ptr + c)
    x_row = x_row + bias_val

    tl.store(out_ptr + ((b * C + c) * H + h) * W + offs_w, x_row, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.num_parameters = num_parameters
        self.in_channels = in_channels
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C * H,)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            B, C, H, W,
            BLOCK_H=1, BLOCK_W=triton.next_power_of_2(W),
        )
        return out
