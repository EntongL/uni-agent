import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layernorm_kernel(
    X, W, B, OUT,
    M, N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(X + row * N + offs)
    x = tl.sigmoid(x)
    mean = tl.sum(x, axis=0) / N
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs)
    b = tl.load(B + offs)
    y = xc * rstd * w + b
    tl.store(OUT + row * N + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        M = x.numel() // N
        BLOCK_N = triton.next_power_of_2(N)
        _sigmoid_layernorm_kernel[(M,)](
            x, self.weight, self.bias, out,
            M, N, self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
