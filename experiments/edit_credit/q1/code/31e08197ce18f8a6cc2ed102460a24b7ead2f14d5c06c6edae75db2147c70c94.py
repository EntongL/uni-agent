import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _load_channel_tile(X, c, start, NL, N, C, L, base, nstride, offs, BLOCK_NL: tl.constexpr):
    idx = start + offs
    mask = idx < NL
    n = idx // L
    l = idx - n * L
    addr = base + n * nstride + l
    return tl.load(X + addr, mask=mask, other=0.0), mask


@triton.jit
def _bn_mean_var_kernel(
    X,            # *f32 (N, C, L)
    MeanOut,      # *f32 (C,)
    VarOut,       # *f32 (C,) unbiased
    RMeanOut,     # *f32 (C,) running_mean
    RVarOut,      # *f32 (C,) running_var
    N, C, L,
    eps, momentum,
    DO_RUN: tl.constexpr,
    BLOCK_NL: tl.constexpr,
):
    c = tl.program_id(0)
    NL = N * L
    base = c * L
    nstride = C * L
    offs = tl.arange(0, BLOCK_NL)

    # pass 1: mean
    s = tl.zeros((BLOCK_NL,), dtype=tl.float32)
    for start in range(0, NL, BLOCK_NL):
        v, _ = _load_channel_tile(X, c, start, NL, N, C, L, base, nstride, offs, BLOCK_NL)
        s += v
    mean = tl.sum(s) / NL

    # pass 2: sum of (x - mean)^2  (two-pass, numerically stable)
    d = tl.zeros((BLOCK_NL,), dtype=tl.float32)
    for start in range(0, NL, BLOCK_NL):
        v, mask = _load_channel_tile(X, c, start, NL, N, C, L, base, nstride, offs, BLOCK_NL)
        dv = v - mean
        d += tl.where(mask, dv * dv, 0.0)
    var_biased = tl.sum(d) / NL
    var_unbiased = var_biased * (NL / (NL - 1))

    tl.store(MeanOut + c, mean)
    tl.store(VarOut + c, var_unbiased)
    if DO_RUN:
        rm = tl.load(RMeanOut + c)
        rv = tl.load(RVarOut + c)
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var_unbiased
        tl.store(RMeanOut + c, new_rm)
        tl.store(RVarOut + c, new_rv)


@triton.jit
def _bn_apply_stack_kernel(
    X,            # *f32 (N, C, L)
    Mean,         # *f32 (C,)
    Var,          # *f32 (C,)
    W,            # *f32 (C,)
    B,            # *f32 (C,)
    Out,          # *f32 (2, N, C, L)
    N, C, L,
    eps,
    AFFINE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    NCL = N * C * L
    total = 2 * NCL
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < total

    d0 = offs // NCL
    rem = offs - d0 * NCL
    n = rem // (C * L)
    rem2 = rem - n * (C * L)
    c = rem2 // L
    l = rem2 - c * L

    in_addr = n * (C * L) + c * L + l
    xv = tl.load(X + in_addr, mask=mask, other=0.0)

    m = tl.load(Mean + c, mask=mask, other=0.0)
    var = tl.load(Var + c, mask=mask, other=0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (xv - m) * rstd
    if AFFINE:
        w = tl.load(W + c, mask=mask, other=1.0)
        b = tl.load(B + c, mask=mask, other=0.0)
        y = y * w + b

    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats,
        )
        self.eps = eps
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        dev = x.device
        x3 = x.contiguous()

        mean = torch.empty((C,), device=dev, dtype=torch.float32)
        var = torch.empty((C,), device=dev, dtype=torch.float32)

        bn = self.batch_norm
        training = bn.training and bn.track_running_stats
        momentum = bn.momentum
        rm = bn.running_mean
        rv = bn.running_var

        BLOCK_NL = triton.next_power_of_2(max(1, min(N * L, 1024)))
        _bn_mean_var_kernel[(C,)](
            x3, mean, var, rm, rv,
            N, C, L, self.eps, momentum,
            DO_RUN=training, BLOCK_NL=BLOCK_NL,
        )

        if bn.affine:
            w = bn.weight
            b = bn.bias
            affine = True
        else:
            w = torch.ones((C,), device=dev, dtype=torch.float32)
            b = torch.zeros((C,), device=dev, dtype=torch.float32)
            affine = False

        out = torch.empty((2, N, C, L), device=dev, dtype=x3.dtype)
        total = 2 * N * C * L
        BLOCK_E = 256
        grid = (triton.cdiv(total, BLOCK_E),)
        _bn_apply_stack_kernel[grid](
            x3, mean, var, w, b, out,
            N, C, L, self.eps,
            AFFINE=affine, BLOCK_E=BLOCK_E,
        )
        return out


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
