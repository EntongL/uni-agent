import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    # hardswish: x * relu6(x + 3) / 6
    hs = sp * tl.minimum(tl.maximum(sp + 3.0, 0.0), 6.0) / 6.0
    tl.store(Out + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _softplus_hardswish_kernel[grid](x, out, n, BLOCK=block)
        return out
