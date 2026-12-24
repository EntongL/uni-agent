import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(X, OUT, WEIGHT, BIAS, C, HW, eps, BLOCK_HW: tl.constexpr):
    # X: [N, C, HW] contiguous, OUT: [N, C, HW] contiguous
    # Normalize each (n, c) slice using batch statistics (train-mode BN).
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = (n * C + c) * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(WEIGHT + c)
    b = tl.load(BIAS + c)
    y = xc * rstd * w + b
    tl.store(OUT + base + offs, y, mask=mask)


@triton.jit
def _cat_kernel(X1, X2, OUT, N, HW, C1, C2, BLOCK: tl.constexpr):
    # X1: [N, C1, HW], X2: [N, C2, HW], OUT: [N, C1+C2, HW]
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw_block = tl.program_id(2)
    if c < C1:
        src = X1 + (n * C1 + c) * HW
    else:
        src = X2 + (n * C2 + (c - C1)) * HW
    dst = OUT + (n * (C1 + C2) + c) * HW
    start = hw_block * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(src + offs, mask=mask, other=0.0)
    tl.store(dst + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.eps = 1e-5
        self.momentum = 0.1
        self.track_running_stats = True
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('running_mean1', torch.zeros(num_features1))
        self.register_buffer('running_var1', torch.ones(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))
        self.register_buffer('running_mean2', torch.zeros(num_features2))
        self.register_buffer('running_var2', torch.ones(num_features2))

    def forward(self, x1, x2):
        N = x1.shape[0]
        C1 = x1.shape[1]
        C2 = x2.shape[1]
        HW = x1.shape[2] * x1.shape[3]
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        y1 = torch.empty_like(x1c)
        y2 = torch.empty_like(x2c)
        out = torch.empty((N, C1 + C2, HW), device=x1.device, dtype=x1.dtype)

        BLOCK_HW = 1024
        _batchnorm_kernel[(C1, N)](
            x1c, y1, self.weight1, self.bias1, C1, HW, self.eps, BLOCK_HW=BLOCK_HW)
        _batchnorm_kernel[(C2, N)](
            x2c, y2, self.weight2, self.bias2, C2, HW, self.eps, BLOCK_HW=BLOCK_HW)

        BLOCK = 1024
        hw_blocks = (HW + BLOCK - 1) // BLOCK
        _cat_kernel[(N, C1 + C2, hw_blocks)](y1, y2, out, N, HW, C1, C2, BLOCK=BLOCK)
        return out
