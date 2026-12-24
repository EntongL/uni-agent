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

    # softplus(x) = max(x,0) - log(1 + exp(-|x|));  t = exp(-|x|) in [0,1] avoids fp32 overflow
    t = tl.exp(-tl.abs(x))
    sp = tl.maximum(x, 0.0) - tl.log(t + 1.0)
    # mish(x) = x * softplus(x)
    mish = x * sp
    # hardsigmoid (PyTorch default slope=2/3, min_val=1/3, max_val=2/3):  mish/2*(2/3)+1/3
    hs = mish * (1.0 / 3.0) + (1.0 / 3.0)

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
