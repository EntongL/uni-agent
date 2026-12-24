import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr, H: tl.constexpr, W: tl.constexpr, INPUT_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // INPUT_SIZE
    i = pid % INPUT_SIZE

    base = b * INPUT_SIZE * H * W + i * H * W
    rows = tl.arange(0, H)
    cols = tl.arange(0, W)
    vals = tl.load(x_ptr + base + rows[:, None] * W + cols[None, :])
    mask = cols[None, :] >= rows[:, None]
    vals = tl.where(mask, vals, 0.0)
    gelu_vals = 0.5 * vals * (1.0 + tl.math.erf(vals * 0.70710678118654752440))
    bv = tl.load(bias_ptr + i)
    gelu_vals = gelu_vals + bv
    tl.store(out_ptr + base + rows[:, None] * W + cols[None, :], gelu_vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.height, self.width = 32, 32
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        grid = (batch_size * self.input_size,)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, H=self.height, W=self.width, INPUT_SIZE=self.input_size)
        return out
