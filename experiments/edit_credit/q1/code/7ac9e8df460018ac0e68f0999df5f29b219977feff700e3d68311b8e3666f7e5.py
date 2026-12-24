import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(X, Out, eps, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = x * x
    mean = tl.sum(x) / N
    centered = x - mean
    var = tl.sum(centered * centered) / N
    inv = tl.rsqrt(var + eps)
    out = centered * inv
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_N = triton.next_power_of_2(N)
        _square_layernorm_kernel[(x.shape[0],)](
            x, out, self.layer_norm_eps, N, BLOCK_N=BLOCK_N
        )
        return out
