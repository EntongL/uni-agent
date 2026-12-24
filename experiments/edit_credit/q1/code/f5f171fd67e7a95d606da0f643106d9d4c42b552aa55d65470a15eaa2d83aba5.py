import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, OUT, weight, bias, N, C, eps,
                  BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    # single persistent program: LeakyReLU -> per-channel mean/var -> normalize
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < N) & (cols[None, :] < C)
    x = tl.load(X + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)
    y = tl.where(x < 0, x * 0.01, x)
    s = tl.sum(y, axis=0)
    sq = tl.sum(y * y, axis=0)
    mean_c = s / N
    var_c = sq / N - mean_c * mean_c
    rstd = 1.0 / tl.sqrt(var_c + eps)
    w = tl.load(weight + cols)
    b = tl.load(bias + cols)
    out = (y - mean_c[None, :]) * rstd[None, :] * w[None, :] + b[None, :]
    tl.store(OUT + rows[:, None] * C + cols[None, :], out, mask=mask)


@triton.jit
def _fused_noaffine_kernel(X, OUT, N, C, eps,
                           BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < N) & (cols[None, :] < C)
    x = tl.load(X + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)
    y = tl.where(x < 0, x * 0.01, x)
    s = tl.sum(y, axis=0)
    sq = tl.sum(y * y, axis=0)
    mean_c = s / N
    var_c = sq / N - mean_c * mean_c
    rstd = 1.0 / tl.sqrt(var_c + eps)
    out = (y - mean_c[None, :]) * rstd[None, :]
    tl.store(OUT + rows[:, None] * C + cols[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super().__init__()
        self.in_features = in_features
        self.scaling_factor = float(scaling_factor)
        self.affine = bool(affine)
        self.eps = 1e-5
        self.register_buffer("running_mean", torch.zeros(in_features))
        self.register_buffer("running_var", torch.ones(in_features))
        if self.affine:
            self.register_parameter("weight", nn.Parameter(torch.ones(in_features)))
            self.register_parameter("bias", nn.Parameter(torch.zeros(in_features)))

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_C = triton.next_power_of_2(C)
        if self.affine:
            _fused_kernel[(1,)](x, out, self.weight, self.bias, N, C, self.eps,
                                BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        else:
            _fused_noaffine_kernel[(1,)](x, out, N, C, self.eps,
                                         BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return out
