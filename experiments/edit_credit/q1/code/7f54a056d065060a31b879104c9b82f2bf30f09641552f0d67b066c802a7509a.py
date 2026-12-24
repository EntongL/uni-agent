import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # mish: x * softplus(x) = x * log(1 + exp(x))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * softplus
    y = mish * 0.5
    # hardsigmoid (default slope 0.2, min_val -3.0, max_val 3.0)
    y = (y + 3.0) * 0.2
    y = tl.maximum(0.0, tl.minimum(1.0, y))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        N = x2.numel()
        out = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
