import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_rem(x_ptr, weight_ptr, bias_ptr, out_ptr,
            HW, HW_PER_C, C, eps, TILE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = b * HW_PER_C + c * HW
    offs = tl.arange(0, TILE)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / HW
    xc = x - mean
    rstd = 1.0 / tl.sqrt(tl.sum(xc * xc) / HW + eps)
    w = tl.load(weight_ptr + c)
    bi = tl.load(bias_ptr + c)
    y = xc * rstd * w + bi
    q = y / 2.0
    y = y - tl.floor(q) * 2.0
    tl.store(out_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        self.register_buffer('weight', torch.ones(num_channels))
        self.register_buffer('bias', torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        HW_PER_C = C * HW
        out = torch.empty_like(x)
        TILE = triton.next_power_of_2(HW)
        _gn_rem[(B, C)](x, self.weight, self.bias, out,
                        HW, HW_PER_C, C, self.eps, TILE=TILE)
        return out
