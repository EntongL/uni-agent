import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_16ch(
    X, OUT, W, B,
    Hw,               # H*W = 784
    S,                # group size = C/Hw = 16 (channels per group, contiguous in C)
    eps,
    AFFINE,
    BLOCK_SIZE: tl.constexpr,
):
    N = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)
    s = tl.program_id(3)

    C = Hw * S
    base = N * C * Hw
    g0 = s * S
    ch_off = g0 * Hw + h * Hw + w

    acc_mean = tl.zeros((), dtype=X.dtype.element_ty)
    acc_sq = tl.zeros((), dtype=X.dtype.element_ty)
    for j in tl.static_range(S):
        x = tl.load(X + base + ch_off + j * Hw)
        acc_mean += x
        acc_sq += x * x
    mean = acc_mean / S
    var = acc_sq / S - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    wv = tl.load(W + g0)
    bv = tl.load(B + g0)
    for j in tl.static_range(S):
        x = tl.load(X + base + ch_off + j * Hw)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * wv + bv
        tl.store(OUT + base + ch_off + j * Hw, y)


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
        _gn_16ch[(N, H, W, S)](
            x2, out, self.weight, self.bias,
            Hw, S, self.eps, self.affine,
            BLOCK_SIZE=1,
        )
        return out
