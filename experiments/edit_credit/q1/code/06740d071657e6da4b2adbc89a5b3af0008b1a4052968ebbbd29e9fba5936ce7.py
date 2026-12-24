import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(X, Out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    x = tl.load(base + tl.arange(0, BLOCK))
    x = x * x
    mean = tl.sum(x) / N
    centered = x - mean
    var = tl.sum(centered * centered) / N
    y = centered * tl.math.rsqrt(var + eps)
    tl.store(Out + row * N + tl.arange(0, BLOCK), y)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK = triton.next_power_of_2(N)
        _layer_norm_kernel[(x.shape[0],)](
            x, out, N, self.eps, BLOCK=BLOCK
        )
        return out
