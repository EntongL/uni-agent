import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sq_layernorm_kernel(X, W, B, Y, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    xbase = X + row * N
    ybase = Y + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(xbase + offs, mask=mask, other=0.0)
    s = x * x

    mean = tl.sum(s, axis=0) / N
    diff = s - mean
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = (s - mean) * rstd * w + b
    tl.store(ybase + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        N = self.in_features
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _sq_layernorm_kernel[grid](
            x, self.weight, self.bias, y, self.layer_norm_eps, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
