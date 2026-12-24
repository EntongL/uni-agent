import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tril_bias_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                             batch, height, BLOCK: tl.constexpr, WIDTH: tl.constexpr):
    pid = tl.program_id(0)
    # grid: (batch * height // BLOCK,)
    # each program handles one batch element, one block of rows, all channels
    h0 = (pid % (height // BLOCK)) * BLOCK
    b = pid // (height // BLOCK)
    rows = h0 + tl.arange(0, BLOCK)
    cols = tl.arange(0, WIDTH)
    w = tl.load(weight_ptr)
    for c in tl.range(0, 3):
        base = b * 3 * height * WIDTH + c * height * WIDTH
        x = tl.load(x_ptr + base + rows[:, None] * WIDTH + cols[None, :],
                    mask=(rows < height)[:, None], other=0.0)
        y = tl.where(x > 0, x, w * x)
        y = tl.where(cols[None, :] <= rows[:, None], y, 0.0)
        bias_val = tl.load(bias_ptr + c)
        y = y + bias_val
        tl.store(out_ptr + base + rows[:, None] * WIDTH + cols[None, :],
                 y, mask=(rows < height)[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        batch, _, height, width = x.shape
        BLOCK = 32
        grid = (batch * (height // BLOCK),)
        _prelu_tril_bias_kernel[grid](
            x, self.prelu.weight, self.bias, out,
            batch, height, BLOCK=BLOCK, WIDTH=width,
        )
        return out
