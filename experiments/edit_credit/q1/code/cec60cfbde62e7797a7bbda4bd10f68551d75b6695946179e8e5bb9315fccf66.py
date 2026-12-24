import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_cat_kernel(X1, X2, Out,
                     HW, C1, C2, eps,
                     BLOCK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    if c < C1:
        base = (n * C1 + c) * HW
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, HW, BLOCK):
            mask = off + tl.arange(0, BLOCK) < HW
            acc += tl.load(X1 + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        mean = tl.sum(acc) / HW
        acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, HW, BLOCK):
            mask = off + tl.arange(0, BLOCK) < HW
            d = tl.load(X1 + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0) - mean
            acc2 += d * d
        var = tl.sum(acc2) / HW
        inv = 1.0 / tl.sqrt(var + eps)
        for off in range(0, HW, BLOCK):
            mask = off + tl.arange(0, BLOCK) < HW
            v = tl.load(X1 + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
            tl.store(Out + base + off + tl.arange(0, BLOCK), (v - mean) * inv, mask=mask)
    else:
        c2 = c - C1
        base = (n * C2 + c2) * HW
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, HW, BLOCK):
            mask = off + tl.arange(0, BLOCK) < HW
            acc += tl.load(X2 + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        mean = tl.sum(acc) / HW
        acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, HW, BLOCK):
            mask = off + tl.arange(0, BLOCK) < HW
            d = tl.load(X2 + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0) - mean
            acc2 += d * d
        var = tl.sum(acc2) / HW
        inv = 1.0 / tl.sqrt(var + eps)
        obase = (n * (C1 + C2) + c) * HW
        for off in range(0, HW, BLOCK):
            mask = off + tl.arange(0, BLOCK) < HW
            v = tl.load(X2 + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
            tl.store(Out + obase + off + tl.arange(0, BLOCK), (v - mean) * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.C1 = num_features1
        self.C2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = self.C2
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        grid = (N, C1 + C2)
        _bn2d_cat_kernel[grid](
            x1, x2, out,
            HW, C1, C2, self.eps,
            BLOCK=1024,
        )
        return out
