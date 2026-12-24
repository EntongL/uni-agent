import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_group(
    X, OUT, W, B,
    N, C, HW, G, S, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # grid (N*G): n = pid//G, g = pid%G
    pid = tl.program_id(0)
    n = pid // G
    g = pid % G
    g0 = g * S

    # region offset for channel g0, hw block b (contiguous HW slice)
    base = n * C * HW + g0 * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    mean = tl.zeros((), dtype=X.dtype.element_ty)
    var = tl.zeros((), dtype=X.dtype.element_ty)
    for b in tl.static_range(S):
        ptr = base + b * HW + offs
        x = tl.load(X + ptr, mask=mask, other=0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / S
    var = var / S - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    wv = tl.load(W + g0)
    bv = tl.load(B + g0)
    for b in tl.static_range(S):
        ptr = base + b * HW + offs
        x = tl.load(X + ptr, mask=mask, other=0.0)
        y = (x - mean) * rstd * wv + bv
        tl.store(OUT + ptr, y, mask=mask)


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
        HW = H * W
        G = C // HW          # num_groups
        S = C // G           # channels per group
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        _gn_group[(N * G,)](
            x2, out, self.weight, self.bias,
            N, C, HW, G, S, self.eps,
            BLOCK_SIZE=1024,
        )
        return out
