import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(X, W, B, OUT, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    s = x * x
    mean = tl.sum(s) / N
    diff = tl.where(mask, s - mean, 0.0)
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W + offs, mask=mask, other=1.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = (diff * rstd) * w + b
    tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.register_buffer('weight', torch.ones(in_features))
        self.register_buffer('bias', torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        _square_layernorm_kernel[(x.shape[0],)](x, self.weight, self.bias, out,
                                                self.in_features, self.eps,
                                                BLOCK=triton.next_power_of_2(self.in_features))
        return out
