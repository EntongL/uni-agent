import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # softplus: log(1 + exp(x)) computed stably
    sp = tl.log1p(tl.exp(x))
    # hardswish: x * relu6(x + 3) / 6
    relu6 = tl.maximum(tl.minimum(sp + 3.0, 6.0), 0.0)
    out = sp * relu6 / 6.0
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_hardswish_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
