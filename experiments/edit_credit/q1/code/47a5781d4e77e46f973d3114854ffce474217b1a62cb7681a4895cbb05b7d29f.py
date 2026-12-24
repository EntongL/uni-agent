import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    two_x = 2.0 * x
    e = tl.exp2(two_x * 1.4426950408889634)
    t = (e - 1.0) / (e + 1.0)

    # silu(t) = t * sigmoid(t) = t / (1 + exp(-t))
    sig = 1.0 / (1.0 + tl.exp2(-t * 1.4426950408889634))
    y = t * sig
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
