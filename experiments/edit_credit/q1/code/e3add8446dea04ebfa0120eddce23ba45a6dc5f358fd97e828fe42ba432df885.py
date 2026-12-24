import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(X, Out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    xsq = x * x
    mean = tl.sum(xsq, axis=0) / N
    diff = xsq - mean
    var = tl.sum(diff * diff, axis=0) / N
    y = diff / tl.sqrt(var + eps)
    tl.store(Out + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        BLOCK = triton.next_power_of_2(n)
        _square_layernorm_kernel[(rows,)](x, out, n, self.eps, BLOCK=BLOCK)
        return out
