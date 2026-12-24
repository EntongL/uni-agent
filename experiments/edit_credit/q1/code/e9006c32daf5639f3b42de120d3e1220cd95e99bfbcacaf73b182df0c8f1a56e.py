import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_div2_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # nn.Mish: x * softplus(x) = x * log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    mish = x * sp
    # x = mish / 2.0
    half = mish / 2.0
    # F.hardsigmoid: clamp(0.2 * x + 0.5, 0, 1)  (explicit min/max graph)
    hs = half * 0.2 + 0.5
    hs = tl.maximum(hs, 0.0)
    hs = tl.minimum(hs, 1.0)
    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_div2_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
