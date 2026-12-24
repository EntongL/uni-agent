import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(X, W, B, OUT, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    mask = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(base + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
    x = x * x
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
    b = tl.load(B + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    tl.store(OUT + row * N + tl.arange(0, BLOCK_SIZE), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        _square_layernorm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out, self.eps, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
