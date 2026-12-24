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
    # Welford's online mean/variance over the N rows for each channel c.
    c = tl.program_id(0)
    base = X + c
    mean = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for start in range(0, C, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        n = tl.sum(mask.to(tl.float32))
        delta = x - mean
        mean = mean + delta / n
        delta2 = x - mean
        m2 = m2 + delta * delta2
        count = count + n
    var = m2 / count
    tl.store(SUM + c, mean)
    tl.store(SUMSQ + c, var)


@triton.jit
def _bn_apply_kernel(X, MEAN, VAR, W, B, Y, C, AFFINE: tl.constexpr,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    N = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < N
    c = offs % C
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(MEAN + c, mask=mask, other=0.0)
    var = tl.load(VAR + c, mask=mask, other=0.0)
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

        y = torch.empty_like(x)
        _leaky_relu_kernel[(triton.cdiv(N, 256),)](x, y, N, BLOCK_SIZE=256)

        mean_buf = torch.empty(C, device=dev, dtype=torch.float32)
        var_buf = torch.empty(C, device=dev, dtype=torch.float32)
        _bn_stats_kernel[(C,)](y, mean_buf, var_buf, C, BLOCK_SIZE=256)

        out = torch.empty_like(x)
        _bn_apply_kernel[(triton.cdiv(N, 256),)](
            y, mean_buf, var_buf, self.weight, self.bias, out,
            C, AFFINE=self.affine, BLOCK_SIZE=256)
        return out
