import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, mean, rstd,
                     C, HW, eps,
                     BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    _acc = tl.zeros((), dtype=tl.float32)
    _acc2 = tl.zeros((), dtype=tl.float32)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        m = idx < HW
        v = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        _acc += tl.sum(v)
        _acc2 += tl.sum(v * v)
    mu = _acc / HW
    var = _acc2 / HW - mu * mu
    var = tl.maximum(var, 0.0)
    r = 1.0 / tl.sqrt(var + eps)
    tl.store(mean + n * C + c, mu)
    tl.store(rstd + n * C + c, r)


@triton.jit
def _gn_apply_kernel(X, Out, mean, rstd, Weight, Bias,
                     C, HW, eps,
                     BLOCK_SIZE: tl.constexpr, AFFINE: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * C + c) * HW
    mu = tl.load(mean + n * C + c)
    r = tl.load(rstd + n * C + c)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, HW, BLOCK_SIZE):
        idx = start + offs
        m = idx < HW
        v = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        y = (v - mu) * r
        if AFFINE:
            w = tl.load(Weight + c).to(tl.float32)
            b = tl.load(Bias + c).to(tl.float32)
            y = y * w + b
        tl.store(Out + base + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        dev = x.device
        mean = torch.empty((N, C), device=dev, dtype=torch.float32)
        rstd = torch.empty((N, C), device=dev, dtype=torch.float32)
        _gn_stats_kernel[(N, C)](x, mean, rstd, C, HW, self.eps, BLOCK_SIZE=1024)
        _gn_apply_kernel[(N, C)](x, out, mean, rstd, self.weight, self.bias,
                                 C, HW, self.eps, BLOCK_SIZE=1024, AFFINE=self.affine)
        return out
