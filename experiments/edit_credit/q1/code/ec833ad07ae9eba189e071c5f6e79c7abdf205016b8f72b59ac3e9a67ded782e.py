import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_per_channel(
    X, OUT, W, B,
    M,              # number of spatial*batch elements per channel (N*H*W)
    eps,
    AFFINE,
    BLOCK_SIZE: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * M
    offs = tl.arange(0, BLOCK_SIZE)

    mean = tl.zeros((), dtype=X.dtype.element_ty)
    var = tl.zeros((), dtype=X.dtype.element_ty)
    for start in range(0, M, BLOCK_SIZE):
        idx = start + offs
        mask = idx < M
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / M
    var = var / M - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, M, BLOCK_SIZE):
        idx = start + offs
        mask = idx < M
        x = tl.load(X + base + idx, mask=mask, other=0.0)
        y = (x - mean) * rstd
        if AFFINE:
            w = tl.load(W + c)
            b = tl.load(B + c)
            y = y * w + b
        tl.store(OUT + base + idx, y, mask=mask)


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
        M = N * H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        _gn_per_channel[(C,)](
            x2, out, self.weight, self.bias,
            M, self.eps, self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
