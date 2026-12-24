import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_reduce(x_ptr, mean_ptr, rstd_ptr, HW, HW_PER_C, C, TILE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = b * HW_PER_C + c * HW
    offs = tl.arange(0, TILE)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    s = tl.sum(x)
    s2 = tl.sum(x * x)
    tl.store(mean_ptr + b * C + c, s)
    tl.store(rstd_ptr + b * C + c, s2)


@triton.jit
def _gn_apply(x_ptr, weight_ptr, bias_ptr, mean_ptr, rstd_ptr, out_ptr,
              HW, HW_PER_C, C, eps, TILE: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = b * HW_PER_C + c * HW
    offs = tl.arange(0, TILE)
    mask = offs < HW
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.load(mean_ptr + b * C + c) / HW
    rstd2 = tl.load(rstd_ptr + b * C + c) / HW
    rstd = 1.0 / tl.sqrt(rstd2 - mean * mean + eps)
    w = tl.load(weight_ptr + c)
    bi = tl.load(bias_ptr + c)
    y = (x - mean) * rstd * w + bi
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
        mean = torch.empty(B, C, device=x.device, dtype=torch.float32)
        rstd = torch.empty(B, C, device=x.device, dtype=torch.float32)
        TILE = triton.next_power_of_2(HW)
        _gn_reduce[(B, C)](x, mean, rstd, HW, HW_PER_C, C, TILE=TILE)
        _gn_apply[(B, C)](x, self.weight, self.bias, mean, rstd, out,
                          HW, HW_PER_C, C, self.eps, TILE=TILE)
        return out
