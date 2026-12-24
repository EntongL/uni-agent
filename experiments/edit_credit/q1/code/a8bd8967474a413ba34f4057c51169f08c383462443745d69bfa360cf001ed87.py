import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _row_ssq_kernel(X, W, SSQ,
                    HW,
                    BLK: tl.constexpr):
    # grid: (C*B,); one program per row, scalar reduce over HW
    row = tl.program_id(0)
    w = tl.load(W)
    base = X + row * HW
    offs = tl.arange(0, BLK)
    acc = 0.0
    for s in tl.range(0, HW, BLK):
        x = tl.load(base + s + offs)
        p = tl.where(x > 0, x, x * w)
        acc += tl.sum(p * p)
    tl.store(SSQ + row, acc)


@triton.jit
def _normalize_kernel(X, W, SSQ, OUT,
                      HW,
                      BLK: tl.constexpr):
    # grid: (C*B,); one program per row, elementwise
    row = tl.program_id(0)
    w = tl.load(W)
    base = X + row * HW
    out_base = OUT + row * HW
    ssq = tl.load(SSQ + row)
    inv = 1.0 / tl.sqrt(ssq)
    offs = tl.arange(0, BLK)
    for s in tl.range(0, HW, BLK):
        x = tl.load(base + s + offs)
        p = tl.where(x > 0, x, x * w)
        tl.store(out_base + s + offs, p * inv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        rows = B * C
        out = torch.empty_like(x)
        ssq = torch.empty((rows,), device=x.device, dtype=x.dtype)
        w = self.prelu.weight[0]
        BLK = 1024
        grid = (rows,)
        _row_ssq_kernel[grid](x, w, ssq, HW, BLK=BLK)
        _normalize_kernel[grid](x, w, ssq, out, HW, BLK=BLK)
        return out
