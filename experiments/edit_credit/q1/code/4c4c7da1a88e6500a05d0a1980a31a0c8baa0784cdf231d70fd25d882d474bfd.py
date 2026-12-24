import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                            B, C, H, W,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    # linear index over [B, C, H, W]
    row = offs % W
    col = (offs // W) % H
    batch = offs // (W * H * C)
    chan = (offs // (W * H)) % C

    mask = offs < (B * C * H * W)
    xv = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr)  # scalar PReLU weight (num_parameters == 1)
    bias = tl.load(bias_ptr + chan, mask=mask)

    y = tl.where(xv >= 0, xv, w * xv)
    # tril over last two dims: keep where row >= col
    y = tl.where(row >= col, y, 0.0)
    y = y + bias
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            B, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
