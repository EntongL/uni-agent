import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, bias_ptr, out_ptr, IS, W: tl.constexpr, HW: tl.constexpr):
    pid = tl.program_id(0)
    s = pid % IS
    base = x_ptr + (pid * HW)
    cols = tl.arange(0, HW)
    h = cols // W
    w = cols % W
    vals = tl.load(base + cols)
    vals = tl.where(w >= h, vals, 0)
    vals = vals * 0.5 * (1.0 + tl.erf(vals * 0.70710678118654752440))
    vals = vals + tl.load(bias_ptr + s)
    tl.store(out_ptr + (pid * HW) + cols, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.isz = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (self.isz * x.shape[0],)
        _kernel[grid](x, self.bias, out, self.isz, 32, 1024, num_warps=8)
        return out
