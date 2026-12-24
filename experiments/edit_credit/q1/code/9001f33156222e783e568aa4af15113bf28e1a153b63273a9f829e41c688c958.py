import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_silu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(X + offs, mask=m)
    f = tl.floor(x)
    hf = f * 0.5
    frac = x - hf
    hi = tl.where((tl.abs(frac) == 0.5) & (f < 0), 1.0, 0.0)
    g = f + hi
    sg = 1.0 / (1.0 + tl.exp(-g))
    out = g * sg
    tl.store(OUT + offs, out, mask=m)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        n_elements = x.numel()
        if n_elements == 0:
            return x.new_empty(orig_shape)
        x = x.contiguous().view(-1)
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (_ceil_div(n_elements, BLOCK_SIZE),)
        _floor_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
