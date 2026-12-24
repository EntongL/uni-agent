import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single fused kernel: one program per channel computes per-channel mean and
# biased (population) variance over the (N, L) reduction dims, updates running
# stats, then normalizes + applies affine and writes BOTH stacked copies.
# One kernel launch (grid = C); no host-side min()/max() sizing.
@triton.jit
def _bn1d_stack_fused(
    X,            # *f32 (N, C, L) contiguous
    W,            # *f32 (C,) affine weight
    B,            # *f32 (C,) affine bias
    RMean,        # *f32 (C,) running_mean (in/out)
    RVar,         # *f32 (C,) running_var (in/out)
    Out,          # *f32 (2, N, C, L) contiguous
    N, C, L,
    eps, momentum,
    DO_RUN: tl.constexpr,
    AFFINE: tl.constexpr,
    TILE: tl.constexpr,
):
    c = tl.program_id(0)
    NL = N * L
    CL = C * L
    NCL = N * C * L
    cL = c * L

    offs = tl.arange(0, TILE)

    # ---- pass A: mean over (n, l) for channel c ----
    s = tl.zeros((TILE,), dtype=tl.float32)
    for start in range(0, NL, TILE):
        idx = start + offs
        m = idx < NL
        n = idx // L
        l = idx - n * L
        addr = n * CL + cL + l
        v = tl.load(X + addr, mask=m, other=0.0)
        s += v
    mean = tl.sum(s) / NL

    # ---- pass B: biased variance = sum((x-mean)^2)/NL ----
    d = tl.zeros((TILE,), dtype=tl.float32)
    for start in range(0, NL, TILE):
        idx = start + offs
        m = idx < NL
        n = idx // L
        l = idx - n * L
        addr = n * CL + cL + l
        v = tl.load(X + addr, mask=m, other=0.0)
        dv = v - mean
        d += tl.where(m, dv * dv, 0.0)
    var = tl.sum(d) / NL
    rstd = 1.0 / tl.sqrt(var + eps)

    if DO_RUN:
        rm = tl.load(RMean + c)
        rv = tl.load(RVar + c)
        tl.store(RMean + c, (1.0 - momentum) * rm + momentum * mean)
        tl.store(RVar + c, (1.0 - momentum) * rv + momentum * var)

    if AFFINE:
        wc = tl.load(W + c)
        bc = tl.load(B + c)
    else:
        wc = 1.0
        bc = 0.0

    # ---- pass C: normalize + affine, write both stacked copies ----
    for start in range(0, NL, TILE):
        idx = start + offs
        m = idx < NL
        n = idx // L
        l = idx - n * L
        base = n * CL + cL + l
        v = tl.load(X + base, mask=m, other=0.0)
        y = (v - mean) * rstd * wc + bc
        tl.store(Out + base, y, mask=m)
        tl.store(Out + NCL + base, y, mask=m)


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
        bn = self.batch_norm

        if bn.affine:
            w = bn.weight
            b = bn.bias
            affine = True
        else:
            w = torch.ones((C,), device=dev, dtype=torch.float32)
            b = torch.zeros((C,), device=dev, dtype=torch.float32)
            affine = False

        training = bool(bn.training and bn.track_running_stats)
        out = torch.empty((2, N, C, L), device=dev, dtype=x3.dtype)

        # fixed power-of-two tile constant; no host min()/max()
        TILE = 512
        _bn1d_stack_fused[(C,)](
            x3, w, b, bn.running_mean, bn.running_var, out,
            N, C, L, self.eps, bn.momentum,
            DO_RUN=training, AFFINE=affine, TILE=TILE,
        )
        return out


def get_inputs():
    x = torch.randn(16, 64, 100)
    return [x]


def get_init_inputs():
    return [64]
