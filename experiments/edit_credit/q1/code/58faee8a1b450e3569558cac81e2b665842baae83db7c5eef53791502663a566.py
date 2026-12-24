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
def _bn_mean_kernel(X, MEAN, B, C, L, BLOCK_SIZE: tl.constexpr):
    # X is (B, C, L) contiguous. Per-channel mean over (B, L).
    c = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    for b in range(0, B):
        base = X + (b * C + c) * L
        for start in range(0, L, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < L
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(x)
    tl.store(MEAN + c, total / (B * L))


@triton.jit
def _bn_var_kernel(X, MEAN, VAR, B, C, L, BLOCK_SIZE: tl.constexpr):
    # Per-channel variance = mean((x - mean)^2) over (B, L).
    c = tl.program_id(0)
    mean = tl.load(MEAN + c)
    total = tl.zeros((), dtype=tl.float32)
    for b in range(0, B):
        base = X + (b * C + c) * L
        for start in range(0, L, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < L
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            d = x - mean
            total += tl.sum(d * d)
    tl.store(VAR + c, total / (B * L))


@triton.jit
def _bn_apply_kernel(X, MEAN, VAR, W, B, Y, C, L, AFFINE: tl.constexpr,
                     BLOCK_SIZE: tl.constexpr):
    # X is (B, C, L) contiguous; flat index f -> c = (f // L) % C.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    N = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < N
    c = (offs // L) % C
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
        dev = x.device

        if x.dim() == 2:
            B, Cdim = x.shape
            L = 1
        else:
            B, Cdim, L = x.shape
        Ntot = x.numel()

        y = torch.empty_like(x)
        _leaky_relu_kernel[(triton.cdiv(Ntot, 256),)](x, y, Ntot, BLOCK_SIZE=256)

        mean_buf = torch.empty(C, device=dev, dtype=torch.float32)
        var_buf = torch.empty(C, device=dev, dtype=torch.float32)
        _bn_mean_kernel[(C,)](y, mean_buf, B, C, L, BLOCK_SIZE=256)
        _bn_var_kernel[(C,)](y, mean_buf, var_buf, B, C, L, BLOCK_SIZE=256)

        out = torch.empty_like(x)
        _bn_apply_kernel[(triton.cdiv(Ntot, 256),)](
            y, mean_buf, var_buf, self.weight, self.bias, out,
            C, L, AFFINE=self.affine, BLOCK_SIZE=256)
        return out
