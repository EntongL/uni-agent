import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_kernel(X, Out, F1, H, W, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % F1
    n = pid // F1
    base = (n * F1 + c) * H * W
    total = H * W
    total32 = total.to(tl.float32)
    num_tiles = tl.cdiv(total, BLOCK)
    # first pass: mean (accumulate in float64 for precision)
    s = tl.zeros((BLOCK,), dtype=tl.float64)
    for t in range(0, num_tiles):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float64)
        s += x
    mean32 = (tl.sum(s, axis=0).to(tl.float32)) / total32
    # second pass: variance via centered values (stable), accumulate float64
    sc = tl.zeros((BLOCK,), dtype=tl.float64)
    for t in range(0, num_tiles):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float64)
        d = x - (mean32.to(tl.float64))
        sc += d * d
    var32 = (tl.sum(sc, axis=0).to(tl.float32)) / total32
    rstd32 = tl.rsqrt(var32 + eps)
    # third pass: write normalized output
    for t in range(0, num_tiles):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean32) * rstd32
        tl.store(Out + base + offs, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        eps = 1e-5
        n1 = x1.shape[0]
        f1 = self.num_features1
        h = x1.shape[2]
        w = x1.shape[3]
        n2 = x2.shape[0]
        f2 = self.num_features2
        out = torch.empty((n1, f1 + f2, h, w), device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        grid1 = (n1 * f1,)
        grid2 = (n2 * f2,)
        _batchnorm2d_kernel[grid1](x1, out, f1, h, w, eps, BLOCK=BLOCK)
        _batchnorm2d_kernel[grid2](x2, out[:, f1:], f2, h, w, eps, BLOCK=BLOCK)
        return out
