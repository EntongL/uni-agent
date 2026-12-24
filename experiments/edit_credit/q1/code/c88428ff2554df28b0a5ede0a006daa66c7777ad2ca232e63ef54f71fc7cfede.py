import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = tl.maximum(x, 0.0)  # relu
    out = tl.where(r > 0.5, r, r * 2.0)
    tl.store(Y + offsets, out, mask=mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = _next_pow2(triton.cdiv(n_elements, 128)) if n_elements > 0 else 1
        BLOCK_SIZE = min(BLOCK_SIZE, 4096)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_where_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
