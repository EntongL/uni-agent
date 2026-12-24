import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layernorm_kernel(X, W, B, Out,
                              N,
                              eps,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)

    # sigmoid
    s = tl.sigmoid(x)

    # layer norm stats
    mean = tl.sum(s, 0) / N
    centered = tl.where(mask, s - mean, 0.0)
    var = tl.sum(centered * centered, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    out = centered * rstd * w + b
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.normalized_shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.numel() // N,)
        _sigmoid_layernorm_kernel[grid](
            x, self.weight, self.bias, out,
            N, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
