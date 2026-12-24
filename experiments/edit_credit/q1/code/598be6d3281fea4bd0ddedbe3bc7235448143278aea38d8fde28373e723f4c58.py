import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_mean_var_kernel(
    X,            # *f32 (N, C, L)
    MeanOut,      # *f32 (C,)
    VarOut,       # *f32 (C,)
    RMeanOut,     # *f32 (C,) running_mean
    RVarOut,      # *f32 (C,) running_var
    N, C, L,
    eps, momentum,
    BLOCK_NL: tl.constexpr,
):
    c = tl.program_id(0)
    # total elements for this channel = N * L
    NL = N * L
    base = c * L  # offset of (n=0, c, l=0); stride between n is C*L
    nstride = C * L

    s = tl.zeros((BLOCK_NL,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_NL,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_NL)
    for start in range(0, NL, BLOCK_NL):
        idx = start + offs
        mask = idx < NL
        # idx -> n = idx // L, l = idx % L
        n = idx // L
        l = idx - n * L
        addr = base + n * nstride + l
        v = tl.load(X + addr, mask=mask, other=0.0)
        s += v
        s2 += v * v
    ssum = tl.sum(s)
    s2sum = tl.sum(s2)
    mean = ssum / NL
    # unbiased variance like torch BatchNorm (correction=1)
    var = s2sum / NL - mean * mean
    # torch uses unbiased: E[x^2]-mean^2 scaled by N/(N-1). Match torch formula.
    var_unbiased = var * (NL / (NL - 1))
    tl.store(MeanOut + c, mean)
    tl.store(VarOut + c, var_unbiased)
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
    W,            # *f32 (C,) weight (affine) or 1s
    B,            # *f32 (C,) bias (affine) or 0s
    Out,          # *f32 (2, N, C, L)
    N, C, L,
    eps,
    AFFINE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    NL = N * L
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
    else:
        w = tl.zeros((BLOCK_E,), dtype=tl.float32) + 1.0
        b = tl.zeros((BLOCK_E,), dtype=tl.float32) + 0.0
        y = y * w + b

    # out addr for (d0, n, c, l) in (2, N, C, L) contiguous
    out_addr = offs
    tl.store(Out + out_addr, y, mask=mask)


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

        momentum = self.batch_norm.momentum
        rm = self.batch_norm.running_mean
        rv = self.batch_norm.running_var

        if self.batch_norm.track_running_stats and self.batch_norm.training:
            rm_in = rm
            rv_in = rv
        else:
            # provide dummy buffers (not written meaningfully)
            rm_in = torch.zeros((C,), device=dev, dtype=torch.float32)
            rv_in = torch.zeros((C,), device=dev, dtype=torch.float32)

        NL = N * L
        BLOCK_NL = triton.next_power_of_2(max(1, min(NL, 1024)))
        _bn_mean_var_kernel[(C,)](
            x3, mean, var, rm_in, rv_in,
            N, C, L, self.eps, momentum,
            BLOCK_NL=BLOCK_NL,
        )

        # affine params
        if self.batch_norm.affine:
            w = self.batch_norm.weight
            b = self.batch_norm.bias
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
