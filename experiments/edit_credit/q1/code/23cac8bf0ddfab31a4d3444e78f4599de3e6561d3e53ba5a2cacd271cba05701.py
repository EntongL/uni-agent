import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, in_channels, height, width,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)
    pid_b = tl.program_id(3)

    # PReLU weight: single shared parameter (num_parameters=1), index 0
    w = tl.load(weight_ptr)

    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # element (b, c, h, w): b*in_channels*height*width + c*height*width + h*width + w
    plane = height * width
    base = x_ptr + pid_b * (in_channels * plane) + pid_c * plane
    ptrs = base + h_off[:, None] * width + w_off[None, :]

    x = tl.load(ptrs)
    # PReLU
    y = tl.where(x > 0, x, x * w)
    # tril: zero where col > row (last two dims h,w)
    y = tl.where(w_off[None, :] <= h_off[:, None], y, 0.0)
    # add bias (in_channels,1,1) -> per channel
    b = tl.load(bias_ptr + pid_c)
    y = y + b

    tl.store(ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        batch, in_channels, height, width = x.shape
        weight = self.prelu.weight
        bias = self.bias.view(-1)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (
            triton.cdiv(height, BLOCK_H),
            triton.cdiv(width, BLOCK_W),
            in_channels,
            batch,
        )
        _prelu_tril_bias_kernel[grid](
            x, weight, bias, out,
            batch, in_channels, height, width,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
