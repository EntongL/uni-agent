import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    acc = tl.prod(x, axis=0)
    tl.store(OUT + pid, acc)


def _prod(x):
    x = x.contiguous()
    N = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    partial = torch.empty(grid[0], dtype=x.dtype, device=x.device)
    _prod_kernel[grid](x, partial, N, BLOCK_SIZE=BLOCK_SIZE)
    # fold the per-program partial products into a single 0-d scalar
    prod = partial[0]
    for i in range(1, partial.shape[0]):
        prod = prod * partial[i]
    return prod


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        prod = _prod(x)
        out = torch.argmax(prod)
        return out
