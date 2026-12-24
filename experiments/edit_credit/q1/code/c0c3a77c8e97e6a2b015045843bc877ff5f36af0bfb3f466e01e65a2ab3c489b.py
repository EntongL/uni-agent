import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_per_channel(
    X, OUT, W, B,
    M,               # H*W = 784
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    # grid: (C, N). c = program_id(0), n = program_id(1)
    c = tl.program_id(0)
    n = tl.program_id(1)
    C = tl.num_programs(0)

    xbase = n * C * M + c * M
    obase = c * M * tl.num_programs(1) + n * M

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    mean = tl.zeros((), dtype=X.dtype.element_ty)
    var = tl.zeros((), dtype=X.dtype.element_ty)
    for start in range(0, M, BLOCK_SIZE):
        idx = start + offs
        m = idx < M
        x = tl.load(X + xbase + idx, mask=m, other=0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / M
    var = var / M - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    wv = tl.load(W + c)
    bv = tl.load(B + c)
    for start in range(0, M, BLOCK_SIZE):
        idx = start + offs
        m = idx < M
        x = tl.load(X + xbase + idx, mask=m, other=0.0)
        y = (x - mean) * rstd * wv + bv
        tl.store(OUT + obase + idx, y, mask=m)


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
        M = H * W
        x2 = x.contiguous()
        out = torch.empty(C, N, H, W, device=x2.device, dtype=x2.dtype)
        _gn_per_channel[(C, N)](
            x2, out, self.weight, self.bias,
            M, self.eps,
            BLOCK_SIZE=1024,
        )
        return out
