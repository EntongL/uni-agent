import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Abramowitz & Stegun 7.1.26, |err| < 1.5e-7
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                - 0.284496337) * t + 0.254829592) * t) * tl.exp(-ax * ax)
    return sign * y


@triton.jit
def _prelu_erf_kernel(x_ptr, w_ptr, out_ptr,
                      HW,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(x_ptr + offs, mask=mask)
    c = offs // HW
    w = tl.load(w_ptr + c, mask=mask)
    y = tl.where(x > 0, x, w * x)
    y = _erf_approx(y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels
        self.prelu = nn.PReLU(num_channels)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(HW, BLOCK_SIZE),)
        _prelu_erf_kernel[grid](x, self.prelu.weight, out, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
