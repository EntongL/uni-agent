import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(X, OUT, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # hardswish: x * relu6(x + 3) / 6
    hs = sp * tl.minimum(tl.maximum(sp + 3.0, 0.0), 6.0) / 6.0
    tl.store(OUT + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _softplus_hardswish_kernel[(1,)](x, out, n, BLOCK=4096)
        return out
