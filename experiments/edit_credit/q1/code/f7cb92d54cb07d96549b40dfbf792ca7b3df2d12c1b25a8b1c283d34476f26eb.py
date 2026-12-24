import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             height, BLOCK: tl.constexpr, WIDTH: tl.constexpr):
    pid = tl.program_id(0)
    h0 = pid * BLOCK
    rows = h0 + tl.arange(0, BLOCK)
    cols = tl.arange(0, WIDTH)
    mask_h = rows < height
    for c in tl.range(0, 3):
        x = tl.load(x_ptr + c * height * WIDTH + rows[:, None] * WIDTH + cols[None, :],
                    mask=mask_h[:, None], other=0.0)
        w = tl.load(weight_ptr + c)
        y = tl.where(x > 0, x, w * x)
        y = tl.where(cols[None, :] <= rows[:, None], y, 0.0)
        b = tl.load(bias_ptr + c)
        y = y + b
        tl.store(out_ptr + c * height * WIDTH + rows[:, None] * WIDTH + cols[None, :],
                 y, mask=mask_h[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        height, width = x.shape[2], x.shape[3]
        BLOCK = 32
        grid = (height // BLOCK,)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            height, BLOCK=BLOCK, WIDTH=width,
        )
        return out
