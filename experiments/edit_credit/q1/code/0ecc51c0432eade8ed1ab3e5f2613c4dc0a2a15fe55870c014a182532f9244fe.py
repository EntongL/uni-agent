import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(X, W, B, OUT,
                       M, N,
                       eps,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(base + cols, mask=mask, other=0.0)
    x = x * x

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)

    out = xc * rstd * w + b
    tl.store(OUT + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _layer_norm_kernel[(M,)](
            x, self.weight, self.bias, out,
            M, N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
