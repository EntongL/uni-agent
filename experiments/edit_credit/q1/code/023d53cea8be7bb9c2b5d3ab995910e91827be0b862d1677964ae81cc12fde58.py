import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_per_group(
    X, OUT, W, B,
    N, Hw, S,        # N=batch, Hw=H*W, S=channels-per-group (contiguous in C)
    C,               # C = Hw * S = num_channels
    eps,
    AFFINE: tl.constexpr,
):
    p = tl.program_id(0)
    n = p // S
    s = p % S

    base = n * C * Hw
    g0 = s * S
    hw_off = tl.arange(0, Hw)

    acc_mean = tl.zeros((), dtype=X.dtype.element_ty)
    acc_sq = tl.zeros((), dtype=X.dtype.element_ty)
    for j in tl.static_range(S):
        x = tl.load(X + base + (g0 + j) * Hw + hw_off)
        acc_mean += tl.sum(x)
        acc_sq += tl.sum(x * x)
    mean = acc_mean / S
    var = acc_sq / S - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        wv = tl.load(W + g0)
        bv = tl.load(B + g0)
        for j in tl.static_range(S):
            x = tl.load(X + base + (g0 + j) * Hw + hw_off)
            y = (x - mean) * rstd
            y = y * wv + bv
            tl.store(OUT + base + (g0 + j) * Hw + hw_off, y)
    else:
        for j in tl.static_range(S):
            x = tl.load(X + base + (g0 + j) * Hw + hw_off)
            y = (x - mean) * rstd
            tl.store(OUT + base + (g0 + j) * Hw + hw_off, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        N, C, H, W = x.shape
        Hw = H * W
        S = C // Hw
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x2
            b = x2
        _gn_per_group[(N * S,)](
            x2, out, w, b,
            N, Hw, S, C, self.eps,
            AFFINE=self.affine,
        )
        return out
