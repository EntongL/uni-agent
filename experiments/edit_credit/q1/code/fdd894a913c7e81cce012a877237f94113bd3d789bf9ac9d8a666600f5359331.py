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

    # Compute GELU using Numerical Recipes erf approximation (accurate to ~1.5e-7)
    # erf(x) = sign(x) * (1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x*x))
    # where t = 1 / (1 + 0.3275911 * |x|)
    abs_vals = tl.abs(vals)
    t = 1.0 / (1.0 + 0.3275911 * abs_vals)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_abs = 1.0 - poly * tl.exp(-abs_vals * abs_vals)
    erf_vals = tl.where(vals >= 0, erf_abs, -erf_abs)

    # GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    z = vals * 0.70710678118654752440
    abs_z = tl.abs(z)
    t2 = 1.0 / (1.0 + 0.3275911 * abs_z)
    poly2 = t2 * (0.254829592 + t2 * (-0.284496736 + t2 * (1.421413741 + t2 * (-1.453152027 + t2 * 1.061405429))))
    erf_abs_z = 1.0 - poly2 * tl.exp(-abs_z * abs_z)
    erf_z = tl.where(z >= 0, erf_abs_z, -erf_abs_z)

    gelu_vals = 0.5 * vals * (1.0 + erf_z)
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
