import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x < 0, x * 0.01, x)
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _bn_stats_kernel(Y, mean, var, N, C,
                     BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    c = tl.program_id(0)
    base = Y + c
    s = tl.zeros((BLOCK_N,), dtype=tl.float64)
    sq = tl.zeros((BLOCK_N,), dtype=tl.float64)
    for i in range(0, N, BLOCK_N):
        rows = i + tl.arange(0, BLOCK_N)
        cols = tl.arange(0, BLOCK_C)
        mask = (rows[:, None] < N) & (cols[None, :] < C)
        y = tl.load(base + rows[:, None] * C + cols[None, :], mask=mask, other=0.0).to(tl.float64)
        s += tl.sum(y, axis=1)
        sq += tl.sum(y * y, axis=1)
    mean_c = tl.sum(s) / N
    var_c = tl.sum(sq) / N - mean_c * mean_c
    tl.store(mean + c, mean_c)
    tl.store(var + c, var_c)


@triton.jit
def _bn_apply_kernel(Y, OUT, mean, var, weight, bias, N, C, eps,
                     BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    c = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < N) & (cols[None, :] < C)
    y = tl.load(Y + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)
    m = tl.load(mean + c)
    v = tl.load(var + c)
    rstd = 1.0 / tl.sqrt(v + eps)
    w = tl.load(weight + cols)
    b = tl.load(bias + cols)
    out = (y - m) * rstd * w[None, :] + b[None, :]
    tl.store(OUT + rows[:, None] * C + cols[None, :], out, mask=mask)


@triton.jit
def _bn_apply_noaffine_kernel(Y, OUT, mean, var, N, C, eps,
                              BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    c = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < N) & (cols[None, :] < C)
    y = tl.load(Y + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)
    m = tl.load(mean + c)
    v = tl.load(var + c)
    rstd = 1.0 / tl.sqrt(v + eps)
    out = (y - m) * rstd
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
        n_elements = N * C
        y = torch.empty_like(x)
        _leaky_relu_kernel[(triton.cdiv(n_elements, 1024),)](x, y, n_elements, BLOCK_SIZE=1024)

        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)
        BLOCK_N = min(16, triton.next_power_of_2(N))
        BLOCK_C = triton.next_power_of_2(C)
        _bn_stats_kernel[(C,)](y, mean, var, N, C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)

        out = torch.empty_like(x)
        if self.affine:
            _bn_apply_kernel[(C,)](
                y, out, mean, var, self.weight, self.bias, N, C, self.eps,
                BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        else:
            _bn_apply_noaffine_kernel[(C,)](
                y, out, mean, var, N, C, self.eps, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return out
