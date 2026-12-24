import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_kernel(X, W, B, Mean, Var, Out,
                         HW, C, N, eps,
                         BLOCK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * HW
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        mask = off + tl.arange(0, BLOCK) < HW
        v = tl.load(X + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        acc += v
    mean = tl.sum(acc) / HW
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        mask = off + tl.arange(0, BLOCK) < HW
        v = tl.load(X + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        d = v - mean
        acc2 += d * d
    var = tl.sum(acc2) / HW
    w = tl.load(W + c)
    b = tl.load(B + c)
    inv = 1.0 / tl.sqrt(var + eps)
    for off in range(0, HW, BLOCK):
        mask = off + tl.arange(0, BLOCK) < HW
        v = tl.load(X + base + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        y = (v - mean) * inv * w + b
        tl.store(Out + base + off + tl.arange(0, BLOCK), y, mask=mask)


def _batchnorm2d(x, weight, bias, eps):
    N, C, H, W = x.shape
    out = torch.empty_like(x)
    HW = H * W
    grid = (N, C)
    _batchnorm2d_kernel[grid](
        x, weight, bias, None, None, out,
        HW, C, N, eps,
        BLOCK=1024,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        y1 = _batchnorm2d(x1, self.w1, self.b1, self.eps)
        y2 = _batchnorm2d(x2, self.w2, self.b2, self.eps)
        return torch.cat([y1, y2], dim=1)
