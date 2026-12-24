import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, Out, N: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask)
    x = x * x
    mean = tl.sum(x) / N
    centered = x - mean
    var = tl.sum(centered * centered) / N
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    y = centered * inv * w + b
    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.register_buffer("weight", torch.ones(in_features))
        self.register_buffer("bias", torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n = self.in_features
        _fused_kernel[(n_rows,)](
            x, self.weight, self.bias, out,
            N=n, eps=self.layer_norm_eps, BLOCK=n,
        )
        return out
