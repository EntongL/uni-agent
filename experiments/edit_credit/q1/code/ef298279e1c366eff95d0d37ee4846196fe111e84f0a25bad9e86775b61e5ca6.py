import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, W, OUT,
                            C, HW, CHW,
                            BLK: tl.constexpr):
    # grid: (B, C); one program per (b,c) row, scalar reduce over HW
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = b * CHW + c * HW
    w = tl.load(W)
    offs = tl.arange(0, BLK)
    ssq = 0.0
    for s in tl.range(0, HW, BLK):
        x = tl.load(X + base + s + offs)
        p = tl.where(x > 0, x, x * w)
        ssq += tl.sum(p * p)
    inv = 1.0 / tl.sqrt(ssq)
    for s in tl.range(0, HW, BLK):
        x = tl.load(X + base + s + offs)
        p = tl.where(x > 0, x, x * w)
        tl.store(OUT + base + s + offs, p * inv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        CHW = C * HW
        out = torch.empty_like(x)
        w = self.prelu.weight[0]
        BLK = 1024
        grid = (B, C)
        _prelu_normalize_kernel[grid](x, w, out, C, HW, CHW, BLK=BLK)
        return out
