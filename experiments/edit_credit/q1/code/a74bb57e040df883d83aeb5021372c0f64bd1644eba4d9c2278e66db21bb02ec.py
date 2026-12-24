import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(X, W, OUT, B, C, HW, BLK: tl.constexpr):
    # grid = (B * num_hw_tiles)
    pid = tl.program_id(0)
    num_hw_tiles = tl.cdiv(HW, BLK)
    b = pid // num_hw_tiles
    tile = pid % num_hw_tiles
    off = tile * BLK + tl.arange(0, BLK)
    mask = off < HW
    xbase = b * C * HW
    m = tl.full((BLK,), float("-inf"), tl.float32)
    for c in tl.range(0, C):
        idx = xbase + c * HW + off
        x = tl.load(X + idx, mask=mask).to(tl.float32)
        w = tl.load(W + c)
        val = tl.where(x > 0, x, w * x)
        m = tl.maximum(m, val)
    obase = b * HW
    tl.store(OUT + obase + off, m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        x2d = x.contiguous().view(B, C, HW)
        out = torch.empty((B, HW), device=x.device, dtype=x.dtype)
        weight = self.prelu.weight
        BLK = 128
        num_hw_tiles = triton.cdiv(HW, BLK)
        grid = (B * num_hw_tiles,)
        _prelu_max_kernel[grid](x2d, weight, out, B, C, HW, BLK=BLK)
        return out.view(B, H, Wd)
