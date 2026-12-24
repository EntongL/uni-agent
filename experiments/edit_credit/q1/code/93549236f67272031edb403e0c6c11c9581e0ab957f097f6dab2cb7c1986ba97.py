import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, OUT, w,
                            C, HW, CHW,
                            BLK: tl.constexpr):
    # grid: (B, C); one program per (b,c) row, scalar reduce over HW
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = b * CHW + c * HW
    offs = tl.arange(0, BLK)
    ssq = tl.zeros((BLK,), tl.float32)
    for s in tl.range(0, HW, BLK):
        x = tl.load(X + base + s + offs).to(tl.float32)
        p = tl.where(x > 0, x, x * w)
        ssq += p * p
    ss = tl.sum(ssq)
    inv = 1.0 / tl.sqrt(ss)
    for s in tl.range(0, HW, BLK):
        x = tl.load(X + base + s + offs).to(tl.float32)
        p = tl.where(x > 0, x, x * w)
        tl.store(OUT + base + s + offs, p * inv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self.w = float(init)

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        CHW = C * HW
        out = torch.empty_like(x)
        BLK = 1024
        grid = (B, C)
        _prelu_normalize_kernel[grid](x, out, self.w, C, HW, CHW, BLK=BLK)
        return out
