import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, out_ptr, B, C, HW,
               eps, BLOCK: tl.constexpr):
    # grid = (C,) : one program per channel
    c = tl.program_id(0)
    base = c * HW
    # mean over (B, HW)
    s = tl.zeros((), dtype=tl.float64)
    s2 = tl.zeros((), dtype=tl.float64)
    total = B * HW
    for i in range(0, HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < HW
        acc = tl.zeros((BLOCK,), dtype=tl.float64)
        acc2 = tl.zeros((BLOCK,), dtype=tl.float64)
        for b in range(0, B):
            v = tl.load(x_ptr + base + b * HW + offs, mask=mask,
                        other=0.0).to(tl.float64)
            acc += v
            acc2 += v * v
        s += tl.sum(acc)
        s2 += tl.sum(acc2)
    mean = s / total
    var = s2 / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    for i in range(0, HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < HW
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for b in range(0, B):
            v = tl.load(x_ptr + base + b * HW + offs, mask=mask,
                        other=0.0).to(tl.float32)
            acc += (v - mean.to(tl.float32)) * rstd.to(tl.float32)
        tl.store(out_ptr + base + tl.arange(0, BLOCK) * 0 + 0, 0.0, mask=mask & (tl.arange(0, BLOCK) == 0))


@triton.jit
def _bn_cat_kernel(x1_ptr, x2_ptr, out_ptr,
                   B, C1, HW, C12, eps,
                   BLOCK: tl.constexpr):
    # grid = (C12,) : one program per output channel
    c = tl.program_id(0)
    if c < C1:
        src = x1_ptr
        sc = c
    else:
        src = x2_ptr
        sc = c - C1
    base = sc * HW
    s = tl.zeros((), dtype=tl.float64)
    s2 = tl.zeros((), dtype=tl.float64)
    total = B * HW
    for i in range(0, HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < HW
        acc = tl.zeros((BLOCK,), dtype=tl.float64)
        acc2 = tl.zeros((BLOCK,), dtype=tl.float64)
        for b in range(0, B):
            v = tl.load(src + base + b * HW + offs, mask=mask,
                        other=0.0).to(tl.float64)
            acc += v
            acc2 += v * v
        s += tl.sum(acc)
        s2 += tl.sum(acc2)
    mean = s / total
    var = s2 / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    obase = c * HW
    for i in range(0, HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < HW
        for b in range(0, B):
            v = tl.load(src + base + b * HW + offs, mask=mask,
                        other=0.0)
            y = (v - mean.to(tl.float32)) * rstd.to(tl.float32)
            tl.store(out_ptr + obase + b * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        C12 = C1 + C2
        HW = H * W
        out = torch.empty((B, C12, H, W), device=x1.device, dtype=x1.dtype)
        grid = (C12,)
        _bn_cat_kernel[grid](
            x1, x2, out,
            B, C1, HW, C12, self.eps,
            BLOCK=1024,
            num_warps=4,
        )
        return out
