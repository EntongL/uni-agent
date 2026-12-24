import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_silu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh
    e = tl.exp(2.0 * x)
    tanh_x = (e - 1.0) / (e + 1.0)
    # silu(t) = t * sigmoid(t) = t / (1 + exp(-t))
    sig = tl.sigmoid(tanh_x)
    out = tanh_x * sig
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_silu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
