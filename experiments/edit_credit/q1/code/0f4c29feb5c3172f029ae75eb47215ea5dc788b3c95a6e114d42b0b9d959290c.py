import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x < 0, x * 0.01, x)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _bn_stats_kernel(X, SUM, SUMSQ, C, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    base = X + c
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, C, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    tl.store(SUM + c, total)
    tl.store(SUMSQ + c, total_sq)


@triton.jit
def _bn_apply_kernel(X, SUM, SUMSQ, W, B, Y, C, N, AFFINE: tl.constexpr,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = offs % C
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(SUM + c, mask=mask, other=0.0)
    sq = tl.load(SUMSQ + c, mask=mask, other=0.0)
    mean = s / N
    var = sq / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    xn = (x - mean) * rstd
    if AFFINE:
        w = tl.load(W + c, mask=mask, other=1.0)
        b = tl.load(B + c, mask=mask, other=0.0)
        y = xn * w + b
    else:
        y = xn
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super().__init__()
        self.in_features = in_features
        self.scaling_factor = scaling_factor
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))
        self.register_buffer("running_mean", torch.zeros(in_features))
        self.register_buffer("running_var", torch.ones(in_features))
        self.num_batches_tracked = torch.tensor(0, dtype=torch.int64)

    def forward(self, x):
        x = x.contiguous()
        C = self.in_features
        N = x.numel() // C
        dev = x.device
        dtype = x.dtype

        y = torch.empty_like(x)
        _leaky_relu_kernel[(triton.cdiv(N, 256),)](x, y, N, BLOCK_SIZE=256)

        sum_buf = torch.empty(C, device=dev, dtype=torch.float32)
        sumsq_buf = torch.empty(C, device=dev, dtype=torch.float32)
        _bn_stats_kernel[(C,)](y, sum_buf, sumsq_buf, C, BLOCK_SIZE=256)

        out = torch.empty_like(x)
        _bn_apply_kernel[(triton.cdiv(N, 256),)](
            y, sum_buf, sumsq_buf, self.weight, self.bias, out,
            C, N, AFFINE=self.affine, BLOCK_SIZE=256)
        return out
