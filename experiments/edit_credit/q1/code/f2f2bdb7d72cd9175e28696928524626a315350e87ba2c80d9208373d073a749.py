import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_add_bias_kernel(x_ptr, bias_ptr, out_ptr, HW, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // HW
    hwp = pid % HW
    offs = hwp + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < HW
    x = tl.load(x_ptr + n * HW + offs, mask=mask)
    b = tl.load(bias_ptr + offs, mask=mask)
    y = tl.cos(x) + b
    tl.store(out_ptr + n * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        HW = x.shape[-1] * x.shape[-2]
        N = x.numel() // HW
        BLOCK_SIZE = 16
        grid = (N * HW,)
        _cos_add_bias_kernel[grid](x, self.bias[0], out, HW, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
