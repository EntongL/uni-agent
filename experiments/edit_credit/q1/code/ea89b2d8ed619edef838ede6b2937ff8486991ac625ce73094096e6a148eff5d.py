import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # softplus(x) = ln(1 + exp(x)); branch avoids exp overflow for large |x|
    softplus = tl.where(x > 20.0, x, tl.log(tl.exp(x) + 1.0))
    # mish(x) = x * softplus(x)
    mish = x * softplus
    # x / 2.0
    half = mish * 0.5
    # hardsigmoid (PyTorch default slope=0.2, min_val=0.0, max_val=1.0)
    hs = half * 0.2 + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)

    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
